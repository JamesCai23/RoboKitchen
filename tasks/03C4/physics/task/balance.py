"""Stable gravity-facing support calculation. No changes to body poses during simulation."""
from functools import lru_cache
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from . import objects

def volume_center(points):
    # Signed decomposition about an interior point also handles very small
    # ingredient hulls without cancellation from the absolute coordinates.
    hull=ConvexHull(points)
    inside=points[hull.vertices].mean(0)
    a,b,c=points[hull.simplices].transpose(1,0,2)
    v=np.abs(np.sum(np.cross(b-inside,c-inside)*(a-inside),1))
    return np.average((a+b+c+inside)*.25,axis=0,weights=v)

def plane(meshes, *,broad=False):
    cloud=np.concatenate([m.xyz for m in meshes.values()])
    hull=ConvexHull(cloud)
    eq=hull.equations
    center=cloud.mean(0)
    candidates=eq[:,2]<-.91
    heights=-(eq[:,:3]@center+eq[:,3])
    if broad:
        # Bud density is higher than stem density in the visible mesh. Use the
        # collision volume centroid and retain only actual supporting triangles
        # whose projected centre lies within the three contact points.
        center=volume_center(cloud)
        heights=-(eq[:,:3]@center+eq[:,3])
        tri=cloud[hull.simplices]
        margins=[]
        for j in range(3):
            v=tri[:,j]
            e=tri[:,(j+1)%3]-v
            n=np.cross(eq[:,:3],e)
            n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1.e-15)
            signed=np.sign(np.sum(n*(tri[:,(j+2)%3]-v),axis=1))
            margins.append(signed*np.sum(n*(center-v),axis=1))
        support=np.min(margins,axis=0)
        pool=candidates&(support>0)
        if pool.any():
            candidates=pool
            heights=heights-.43*np.minimum(support,.01)
    best=np.argmin(np.where(candidates,heights,np.inf))
    normal=eq[best,:3]
    r,_=Rotation.align_vectors([0.,0.,-1.],normal)
    return r.as_matrix()

@lru_cache(maxsize=3)
def tool_matrix(tool):
    return np.eye(3) if tool=='brush' else plane(objects.steel(tool=='knife'))

def align(key,meshes):
    if key in ('fork','knife','brush'):rotation=tool_matrix(key)
    elif key.startswith(('herbs','broccoli')):rotation=plane(meshes,broad=True)
    else:return
    for m in meshes.values():
        m.xyz=m.xyz@rotation.T
