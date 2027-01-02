"""Skin of each compliant pod on its 6 x 60 x 6 mm PhysX support."""
import numpy as np
from stations import PLATE

def rest_shape(q):
    # A rounded cross-section with the same resting planes as the rigid core.
    # Keep the natural arc and seed bumps inside the local support envelope.
    rings=q.reshape(-1,12,3).copy()
    centre=rings.mean(1,keepdims=True)
    for axis,gain in ((0,.31),(2,.44)):
        rings[...,axis]-=centre[...,axis]*(1.-gain)
        expansion=1.+.34*np.maximum(0.,1.-(rings[...,1]/.026)**4)
        rings[...,axis]=np.clip(expansion*rings[...,axis],-.003,.003)
    rings[...,1]*=.030/np.abs(rings[...,1]).max()
    return rings

def conformed(rest,position,rotation):
    rings=rest.copy()
    # Flex the tips over the real dish rim. Displace the whole loaded
    # cross-section by its maximum overlap along the plate normal.
    world=rings@rotation.T+position-PLATE
    r=np.linalg.norm(world[...,:2],axis=-1)
    rim=np.interp(r,[.102,.132,.151],[0.,.008,.017])
    overlap=np.where(r<.151,rim-world[...,2],0.)
    bend=np.maximum(0.,overlap.max(axis=1))
    rings+=bend[:,None,None]*rotation[2]
    return rings.reshape(-1,3)

def pod_surfaces(rest,pos,rot):
    """Conform all ten pods from a single completed rigid-body readback."""
    world=rest@rot[:,None].swapaxes(-1,-2)+pos[:,None,None,:]-PLATE
    r=np.linalg.norm(world[...,:2],axis=-1)
    rim=np.interp(r,[.102,.132,.151],[0.,.008,.017])
    overlap=np.where(r<.151,rim-world[...,2],0.)
    bend=np.maximum(0.,overlap.max(axis=2))
    return (rest+bend[:,:,None,None]*rot[:,None,None,2,:]).reshape(len(rest),-1,3)
