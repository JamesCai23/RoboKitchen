"""Volume quadrature over the supplied ladle's union of native solid colliders."""
import numpy as np
from pxr import UsdGeom,UsdPhysics
from .scene import LADLE_SCALE,PATHS

def ladle_material(stage):
    body=stage.GetPrimAtPath(PATHS['ladle'])
    colliders=[p for p in body.GetChildren() if p.HasAPI(UsdPhysics.CollisionAPI)]
    bounds=UsdGeom.BBoxCache(0.,['default','guide','proxy','render'])
    boxes=[]
    for child in colliders:
        box=bounds.ComputeRelativeBound(child,body).ComputeAlignedRange()
        boxes.append(np.asarray([box.GetMin(),box.GetMax()])*LADLE_SCALE)
    boxes=np.array(boxes)
    dx=.00125
    origin=np.floor(boxes[:,0].min(0)/dx)*dx
    shape=np.ceil((boxes[:,1].max(0)-origin)/dx).astype(int)+2
    solid=np.zeros(tuple(shape),dtype=bool)
    cache=UsdGeom.XformCache()
    for child,(lo,hi) in zip(colliders,boxes):
        low=np.maximum(0,np.floor((lo-origin)/dx).astype(int))
        high=np.minimum(shape,np.ceil((hi-origin)/dx).astype(int)+1)
        region=tuple(slice(i,j) for i,j in zip(low,high))
        grid=np.moveaxis(np.indices(tuple(high-low)),0,-1)+low
        xyz=(origin+(grid+.5)*dx)/LADLE_SCALE
        transform=cache.ComputeRelativeTransform(child,body)[0]
        inverse=np.asarray(transform.GetInverse())
        local=xyz@inverse[:3,:3]+inverse[3,:3]
        if child.IsA(UsdGeom.Cube):
            mask=(abs(local)<=UsdGeom.Cube(child).GetSizeAttr().Get()/2).all(-1)
        elif child.IsA(UsdGeom.Cylinder):
            cylinder=UsdGeom.Cylinder(child)
            axis='XYZ'.index(cylinder.GetAxisAttr().Get())
            other=[i for i in range(3) if i!=axis]
            mask=(abs(local[...,axis])<=cylinder.GetHeightAttr().Get()/2)
            mask&=(local[...,other]**2).sum(-1)<=cylinder.GetRadiusAttr().Get()**2
        else:raise ValueError('Unexpected ladle collider '+str(child.GetPath()))
        solid[region]|=mask
    indices=np.argwhere(solid)
    # Aggregate fine occupied voxels without double counting overlapping shells.
    _,group=np.unique(indices//4,axis=0,return_inverse=True)
    count=np.bincount(group)
    centroids=np.stack([np.bincount(group,weights=indices[:,a])/count for a in range(3)],axis=1)
    return origin+(centroids+.5)*dx,count*dx**3*1e6,4*dx


def scoop_footprints(stage,dip,rail_height):
    """Project the exact native metal below each obstructing horizontal plane."""
    from itertools import product
    from scipy.spatial import ConvexHull
    body=stage.GetPrimAtPath(PATHS['ladle'])
    cache=UsdGeom.XformCache()
    planes=(.105-dip+.00045,rail_height-dip+.00045)
    projected=[[],[]]
    for child in body.GetChildren():
        if not child.HasAPI(UsdPhysics.CollisionAPI):continue
        if child.IsA(UsdGeom.Cube):
            verts=np.array(list(product((-1.,1.),repeat=3)))*UsdGeom.Cube(child).GetSizeAttr().Get()/2.
            edges=[(i,i^j) for i in range(8) for j in (1,2,4) if i<(i^j)]
        elif child.IsA(UsdGeom.Cylinder):
            cylinder=UsdGeom.Cylinder(child);n=32
            t=np.arange(n)*2*np.pi/n
            circle=np.column_stack((np.cos(t),np.sin(t)))*cylinder.GetRadiusAttr().Get()/np.cos(np.pi/n)
            axis='XYZ'.index(cylinder.GetAxisAttr().Get())
            verts=np.empty((2*n,3));verts[:,[j for j in range(3) if j!=axis]]=np.tile(circle,(2,1))
            verts[:,axis]=np.repeat([-1.,1.],n)*cylinder.GetHeightAttr().Get()/2.
            edges=[edge for i in range(n) for edge in ((i,(i+1)%n),(i+n,(i+1)%n+n),(i,i+n))]
        else:raise ValueError('Unexpected tool collider '+str(child.GetPath()))
        transform=np.array(cache.ComputeRelativeTransform(child,body)[0])
        verts=(verts@transform[:3,:3]+transform[3,:3])*LADLE_SCALE
        ends=verts[np.asarray(edges)]
        for k,z in enumerate(planes):
            if verts[:,2].min()>z:continue
            projected[k].extend(verts[verts[:,2]<=z,:2])
            cut=ends[(ends[:,0,2]>z)!=(ends[:,1,2]>z)]
            if len(cut):
                t=(z-cut[:,0,2])/(cut[:,1,2]-cut[:,0,2])
                projected[k].extend(cut[:,0,:2]+t[:,None]*(cut[:,1,:2]-cut[:,0,:2]))
    hulls=[]
    for vertices in projected:
        xy=np.asarray(vertices)
        hulls.append(xy[ConvexHull(xy).vertices])
    return (*hulls,.00055)
