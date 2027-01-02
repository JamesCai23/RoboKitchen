"""Muscle fibres, ragged parting planes and the emulsion left on them."""
import numpy as np
from numpy import sin,cos,pi

def fibre_field(u,v,j):
    # Branching bundles run with the cut. Depth, spacing, and the
    # termination of each cleft follow the material coordinates.
    rng=np.random.default_rng(28117+j)
    warp=v+.061*sin(4*u+1.9*j+2*v)+.058*cos(2*u+5*v+j)+.16*u*sin(.71*j)
    fibril=sin(28*warp+.85*sin(8*v+j)+.69*cos(5*u+4*v+j))
    fine=cos(41*warp+1.43*cos(7*v+u-j))
    crack=np.zeros_like(warp);ridge=np.zeros_like(warp)
    for i in range(12):
        a=rng.uniform(-.3,3.65)
        peak=rng.uniform(-1,1)
        path=warp-a+rng.uniform(-.21,.21)*(u-peak)+.026*sin(6*u+a*i)
        taper=np.exp(-((u-peak)/rng.uniform(.26,1.04))**2)
        width=rng.uniform(.046,.13)
        d=(1-cos(path))/width**2
        crack+=np.exp(-1.8*d)*taper
        ridge+=np.exp(-.33*d)*taper
    return fibril,fine,np.minimum(1.25,crack),np.minimum(1.,ridge)

def draped_film(scene,j,xyz,T,angle,p,wet):
    # Irregular capillary tongues draining from torn shoulders down the
    # sides. Trace the parametrised muscle instead of spanning its grooves.
    from .surfaces import rz,blend,tint,vec
    if wet<=1.e-4:return
    rng=np.random.default_rng(996+j)
    n,m=xyz.shape[:2]
    for l in range(8):
        mid=rng.uniform(.10,.9);side=1 if l%2 else -1
        start=rng.uniform(.7,1.66)
        reach=rng.uniform(.45,1.67)
        along=np.linspace(0,1,18)[:,None]
        across=np.linspace(-1,1,8)[None,:]
        th=(start-reach*along)
        if side<0:th=pi-th
        rad=rng.uniform(.014,.065)*wet
        s=mid+along*rng.uniform(-.063,.063)+rad*across*(.09+np.sin(pi*along)**.59)*(1+.36*cos(8*along+l))
        s=np.clip(s,.001,.999)*(n-1)
        v=(th+.04*across+.04*sin(5*along+l))*(m/(2*pi))%m
        a=s.astype(int);b=v.astype(int)
        u=s-a;z=v-b
        def sample(src):
            return sum(src[a+du,(b+dv)%m]*((u if du else 1-u)*(z if dv else 1-z))[...,None]
                       for du in range(2) for dv in range(2))
        cap=(1-across**2)*np.sin(pi*along)**.74
        thick=wet*(.00012+.00032*cap+.00030*np.exp(-40*(along-.76)**2)*cap)
        q=sample(xyz)+vec(0.,cos(th)*thick,sin(th)*thick)
        C=blend([.694,.476,.197],[.925,.768,.454],.51+.31*cap+.15*sin(7*along+j))
        if side<0:q=q[::-1];C=C[::-1]
        temp=sample(T[...,None])[...,0]
        scene.add(q@rz(angle).T+p,C,'film',temp[::-1] if side<0 else temp,'adhered_%02d'%j,wrap=False)
