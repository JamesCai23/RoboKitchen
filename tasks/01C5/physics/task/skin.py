"""Register only visible native instance samples. No USD access from the writer."""
import numpy as np
from . import accel
from .mill import base
accel.kernel.identify_skin.restype=None

def planes(fields):
    # Precompute the invariant supporting plane of each local triangle.
    # Only narrow-phase hits need to fetch triangle vertices for edge tests.
    parent,(local,_,_),_,tri,_=fields
    f=tri[:len(tri)//len(parent)]
    assert f.min()>=0 and f.max()<local.shape[1]
    a,b,c=(local[:,i].astype('d') for i in f.T)
    normal=np.cross(b-a,c-a)
    length=np.linalg.norm(normal,axis=-1,keepdims=True)
    normal/=np.maximum(length,1.e-30)
    return np.ascontiguousarray(np.concatenate((normal,-np.sum(normal*a,axis=2,keepdims=True)),axis=2),dtype='f')

def identify(snapshot,receipt,ids,z,lut):
    fields,paths,live,centres,box,plane=snapshot
    parent,(local,low,high),_,tri,_=fields
    n,width,_=local.shape
    assert (n==len(parent)==len(paths) and centres.shape==(n,3) and box.shape==(2,3)
            and plane.shape==(n,len(tri)//n,4) and plane.dtype==np.float32
            and live.shape==(n,) and live.dtype==np.bool_ and tri.dtype==np.int32
            and all(a.dtype==np.float32 for a in (centres,box,local,low,high,z))
            and ids.dtype==np.uint32 and ids.shape==z.shape==(162,288))
    # Integer pixel (4u+2,4v+2) has its centre at (4u+2.5,4v+2.5).
    # Pinhole camera, row-vector matrices, negative viewing Z. Use THIS
    # frame's measured transforms. Positions are in kitchen table coordinates.
    view=np.asarray(receipt['view'],'d').reshape(4,4)
    projection=np.asarray(receipt['projection'],'d').reshape(4,4)
    camera=np.linalg.inv(view)
    sx,sy=576*projection[0,0],324*projection[1,1]
    ex,ey,ez,origin=camera[:,:3]
    rays=np.array([origin-base,ex*((2.5-576)/sx)+ey*((324-2.5)/sy)-ez,
                   ex*(4/sx),ey*(-4/sy)],'d')
    matches=np.full(len(lut),-1,'i')
    matches[lut!=0]=-2
    ptr=accel.ptr
    accel.kernel.identify_skin(n,width,len(tri)//n,ptr(tri),ptr(local),ptr(plane),ptr(low),ptr(high),
        ptr(live),ptr(centres),ptr(box),ptr(rays),ptr(ids),ptr(z),ids.size,len(matches),ptr(matches))
    return {int(i):paths[matches[i]] for i in np.flatnonzero(matches>=0)}
