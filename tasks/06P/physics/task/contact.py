"""Outer approximations from the complete visible point sets, in actor space."""
import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
from pxr import UsdGeom, UsdPhysics, Vt

X=np.array([1.,0.,0.])
Z=np.array([0.,0.,1.])

def sprig_planes(axis):
    """Circumscribe along the stalk and around two belts of the crown."""
    u=axis/np.linalg.norm(axis)
    a=np.cross(u,[0.,1.,0.])
    a/=np.linalg.norm(a)
    b=np.cross(u,a)
    rings=[u,-u]
    for t,n,shift in ((0.,12,0.),(-.66,10,.5),(.66,10,.25)):
        for angle in (np.arange(n)+shift)*2*np.pi/n:
            rings.append(t*u+np.sqrt(1.-t*t)*(np.cos(angle)*a+np.sin(angle)*b))
    return np.array(rings)

def coin_planes(tip):
    # Planar bonded faces must meet with zero axial gap at reset. Circumscribe
    # the actual rind, including its ridges, and the end scar at the taper.
    t=np.arange(24 if not tip else 16)*np.pi*2/(24 if not tip else 16)
    belt=np.column_stack([np.zeros(len(t)),np.cos(t),np.sin(t)])
    normals=[X,-X,*belt]
    if tip:
        for c in (.53,.88):
            normals.extend(c*tip*X+np.sqrt(1-c*c)*belt[::2])
    return np.array(normals)

def cover(k,path,points,normals,pad,rest,envelope=None):
    # All geometric padding is in the rigid collision mesh. The independent
    # PhysX rest offset only provides a little headroom for the contact solver.
    cloud=np.asarray(points,dtype=np.float32).astype(float)
    support=(cloud@normals.T).max(axis=0)
    if envelope is not None:
        nominal=np.asarray(envelope,dtype=np.float32).astype(float)
        support=np.maximum(support,(nominal@normals.T).max(axis=0))
    support+=pad
    half=np.column_stack((normals,-support))
    corners=HalfspaceIntersection(half,cloud.mean(axis=0)).intersections
    corners=corners.astype(np.float32)
    hull=ConvexHull(corners)
    faces=hull.simplices.copy()
    a,b,c=corners[faces].transpose(1,0,2)
    flip=(np.cross(b-a,c-a)*hull.equations[:,:3]).sum(1)<0
    faces[flip]=faces[flip,::-1]
    # HalfspaceIntersection and Qhull can choose a different coplanar
    # face diagonal on Linux. Preserve the assigned mesh topology only if
    # its vertices already match the fully evaluated local hull exactly.
    if path=='/World/Orders/Actors/cucumber1_coin02/Contact':
        from pathlib import Path
        import json
        ref=json.loads(Path(__file__).with_name('cucumber1_coin02.json').read_text())
        if ref['path']!=path or not np.array_equal(corners,np.asarray(ref['vertices'],np.float32)):
            raise RuntimeError('Authored coin topology does not match the live hull')
        faces=np.asarray(ref['triangles'],dtype=np.int32)
        a,b,c=corners[faces].transpose(1,0,2)
        if np.min(np.sum((a-corners.mean(axis=0))*np.cross(b-a,c-a),axis=1))<=0:
            raise RuntimeError('Inverted contact geometry')
    # Check the actual float32 USD vertices, including caps, before cooking.
    gap=-np.max(cloud@hull.equations[:,:3].T+hull.equations[:,3])
    if gap < np.min(pad)-2.e-8 or len(corners)>64:
        raise ValueError((path,gap,len(corners)))
    m=UsdGeom.Mesh.Define(k.s,path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(corners))
    m.CreateFaceVertexCountsAttr([3]*len(faces))
    m.CreateFaceVertexIndicesAttr(faces.flatten().tolist())
    m.CreateSubdivisionSchemeAttr('none')
    m.CreatePurposeAttr('guide')
    k.collision(m,rest)
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('convexHull')
    k.coverage[path]=dict(vertices=len(cloud),hull_vertices=len(corners),
                          min_mesh_pad_mm=float(gap*1000),rest_mm=1000*rest,
                          support_pad_mm=(1000*np.broadcast_to(pad,len(normals))).tolist())
