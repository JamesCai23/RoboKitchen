"""Two-way ingredient impulses fed into the strand projection."""
import numpy as np
import batch
from recipe import PAN
def contacts(r,x,near,radius,dt=.0125,food_v=None,loads=None):
    node=r.x.reshape(-1,3);vel=r.v.reshape(-1,3)
    available=np.flatnonzero(near)
    if not len(available) or node[:,0].max()<=PAN[0]-.14:return None
    indices,bodies=np.empty((2,len(node)),np.int64)
    distances=np.empty(len(node))
    args=(available,np.ascontiguousarray(x,float),radius,PAN,node,indices,bodies,distances)
    assert len(node)==4680 and all(a.flags.c_contiguous and a.itemsize==8 for a in args)
    n=batch.nearest(len(available),*batch.ptr(*args))
    if n<0:raise RuntimeError("invalid in-pan domain")
    if not n:return None
    ids=indices[:n];body=bodies[:n];dist=distances[:n]
    reaction=np.empty((n,3))
    assert all(v.dtype==np.float64 and v.flags.c_contiguous for v in (r.u,vel))
    if loads is not None:
        assert loads.shape==x.shape and loads.dtype==np.float64 and loads.flags.c_contiguous
    batch.pan_impulses(n,*batch.ptr(ids,body,dist,node,args[1],radius,r.u,vel,reaction),
                       None if loads is None else loads.ctypes.data,dt,r.mass)
    return body,reaction
