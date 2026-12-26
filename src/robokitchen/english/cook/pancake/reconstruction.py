"""Mass-normalized liquid surface from angular finite volumes."""
from functools import lru_cache
import numpy as np

from .batter import DENSITY, MIX_RADIUS


@lru_cache(maxsize=1)
def quadrature():
    n,m=28,96
    radius=np.sqrt((np.arange(n)+.5)/n)[:,None]
    phi=2*np.pi*np.arange(m)[None,:]/m
    xy=np.stack([radius*np.cos(phi),radius*np.sin(phi)],axis=-1)
    phase=2*np.pi*(np.arange(12)+.5)/12
    a=(xy[...,0,None]-.54*np.cos(phase))**2+(xy[...,1,None]-.54*np.sin(phase))**2
    k=np.exp(-a/.17)
    k/=k.sum(axis=(0,1),keepdims=True)
    return xy,k


def liquid_mesh(b,cup=False):
    """Equal-area cells give exactly the remaining liquid volume."""
    from robokitchen.english.cook.bridge.mesh import _surface
    xy,k=quadrature()
    n,m=xy.shape[:2]
    x,y=xy.transpose(2,0,1)
    r=.0285 if cup else MIX_RADIUS
    floor=-.0098 if cup else .0001
    lots=b.cup if cup else b.cells.sum(axis=0)
    area=np.pi*r*r/(n*m)
    if cup:
        grid=np.broadcast_to(lots/(n*m), (n,m,5)).copy()
    else:
        local=k@b.cells
        a=min(1.,b.cv/2.)
        grid=a*local+(1.-a)*lots/(n*m)
    # Denser yolks and surface-bound dry flour collect before hydration.
    # Leave a continuous milk phase between clumps in the initial bowl.
    if not cup:
        a=min(1.,b.cv/1.7)
        rough=.07*np.sin(34*x+17*y)+.04*np.cos(56*y+6*np.sin(x*22))
        mounds=1.+rough
        yolk=np.exp(-((x+.40)**2+(y-.23)**2)/.045)+np.exp(-((x-.06)**2+(y-.38)**2)/.048)
        for j,shape in enumerate((mounds,np.maximum(.03,yolk),np.ones_like(x))):
            k0=grid[:,:,j]
            colour=k0*shape if j==0 else shape
            owner=a*(1. if j==0 else .72)
            grid[:,:,j]=(1.-owner)*k0+owner*lots[j]*colour/colour.sum()
    grams=grid.sum(axis=-1)
    depth=grams*.001/(DENSITY*area)
    if not cup:
        motion=1.+min(.095,b.speed*.45)*np.sin(2.1*x-5.6*y+3.*b.mix_travel)
        depth=depth*motion/(depth*motion).mean()*depth.mean()
    # Soft wetting fringe and surface tension suppress dry-cell discontinuities.
    depth=.30*depth+.70*depth.mean()
    coords=np.dstack((x*r,y*r,floor+depth))
    outer=np.c_[xy[-1]*r,np.full(m,floor)]
    verts,tri=_surface(np.concatenate([outer[None],coords[::-1]]))
    dye=np.array([[.94,.875,.78],[1.,.633,.098],[1.,.988,.931],[1.,.81,.23],[1.,1.,1.]])
    colour=(grid@dye)/np.maximum(grams[:,:,None],1.e-10)
    colour=np.concatenate([colour[-1:],colour[::-1]]).reshape(-1,3)
    return verts,tri,np.clip(colour,0.,1.)**2.2,float(depth.sum()*area*DENSITY*1000.)
