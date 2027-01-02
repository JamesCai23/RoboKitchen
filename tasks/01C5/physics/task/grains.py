"""Dry powder parcels with fixed material coordinates for every floc."""
import numpy as np
from .fragments import shell,repeats

def cloud(count,n,k,r,colour):
    rng=np.random.default_rng(731+k)
    jitter=rng.standard_normal((count,n,3))
    jitter/=np.linalg.norm(jitter,axis=2,keepdims=True)
    jitter*=rng.uniform(.02,1.0,(count,n,1))**.31
    jitter-=jitter.mean(axis=1,keepdims=True)
    size=rng.uniform(.109,.246,(count,n,1))*rng.uniform(.72,1.22,(count,n,3))*r
    if k==3:size*=1.32
    off=jitter*r*(1.40 if k!=3 else 1.16)
    # Preserve the grain identity as neighbouring parcels land or fracture.
    span=rng.normal(0.,.008 if k!=3 else .002,(count,n,1))
    xyz=shell(5,2)[0]
    delta=size[:,:,None]*xyz*rng.normal(1.,.187,(count,n,len(xyz),1))
    shades=np.asarray(colour)*rng.uniform(.91,1.05,(count,n,1))
    c=(shades[:,:,None]/255.)**2.2*rng.normal(1.,.115,(count,n,len(xyz),1))
    from .accel import local_bounds
    return off,size,span,local_bounds(delta),np.clip(c,0.,1.).astype('f')

def geometry(m,mask,k,colour,colour_changed):
    cup=m.measures[k+1]
    live=mask[cup.ii]
    n=224 if k==4 else 131
    if not hasattr(cup,'cloud'):cup.cloud=cloud(len(cup.ii),n,k,cup.r,colour)
    origin,size,span,delta,colour=cup.cloud
    contact=cup.inside
    off=origin.copy() if contact.any() or cup.air.any() else origin
    if contact.any():
        loc=cup.loc[contact,None]+off[contact]
        wall=(cup.R-cup.b)/cup.H
        rad=np.linalg.norm(loc[:,:,:2],axis=2)
        small=size[contact].max(axis=2)
        loc[:,:,2]=np.clip(loc[:,:,2],small,cup.H-small)
        loc[:,:,:2]*=np.minimum(1.,(cup.b+wall*loc[:,:,2]-small)/np.maximum(rad,1.e-9))[:,:,None]
        off[contact]=(loc-cup.loc[contact,None])@cup.Q
    if cup.air.any():
        off[cup.air]+=m.V[cup.ii[cup.air],None]*span[cup.air]
        off[cup.air]*=np.array([1.34,1.34,1.])
    # Retain each floc's own material coordinates. Neither its colour nor
    # the indexing of adjacent flocs changes when it breaks.
    from .accel import slots
    points,box=slots(delta,m.P[cup.ii,None]+off,live)
    return points,repeats(len(live)*n,5,2),colour.reshape(-1,3) if colour_changed else None,None,box
