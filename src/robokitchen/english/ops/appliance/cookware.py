"""Session-only physical geometry for the handles and cookware rims."""
from __future__ import annotations
import numpy as np


def hanging_ring(stage,vessel):
    """Split the original visible torus into closed, cookable 4-facet arcs.

    The room meshes have 52 azimuths and a repeated cross-section endpoint.
    Separate convex bodies on one parent preserve the usable finger opening.
    """
    from pxr import UsdGeom as G,UsdPhysics as P,UsdShade as S
    raw=vessel.GetChild('Loop')
    source=G.Mesh(raw)
    mat=S.MaterialBindingAPI(raw).ComputeBoundMaterial()[0]
    points=np.asarray(source.GetPointsAttr().Get(),float).reshape(11,52,3)
    if not np.allclose(points[0],points[-1],atol=1.e-6):
        raise ValueError('unexpected hanging-loop topology')
    shift=raw.GetAttribute('xformOp:translate').Get()
    for i in range(13):
        xy=points[:-1,(np.arange(5)+4*i)%52]
        block=G.Mesh.Define(stage,vessel.GetPath().AppendChild('Hanger%d'%i))
        block.AddTranslateOp().Set(shift)
        block.CreatePointsAttr(xy.reshape(-1,3).tolist())
        faces=[]
        for b in range(10):
            for a in range(4):
                v=b*5+a
                w=((b+1)%10)*5+a
                faces.append([v,v+1,w+1,w])
        faces.append([b*5 for b in range(10)])
        faces.append([4+b*5 for b in range(9,-1,-1)])
        normal=xy-np.mean(xy,axis=0,keepdims=True)
        normal/=np.linalg.norm(normal,axis=2,keepdims=True)
        block.CreateNormalsAttr(normal.reshape(-1,3).tolist())
        block.SetNormalsInterpolation('vertex')
        block.CreateFaceVertexCountsAttr([len(f) for f in faces])
        block.CreateFaceVertexIndicesAttr([j for f in faces for j in f])
        block.CreateSubdivisionSchemeAttr('none')
        block.CreateDoubleSidedAttr(True)
        S.MaterialBindingAPI.Apply(block.GetPrim()).Bind(mat)
        P.CollisionAPI.Apply(block.GetPrim())
        P.MeshCollisionAPI.Apply(block.GetPrim()).CreateApproximationAttr('convexHull')
    raw.SetActive(False)


def gas_rim(stage,vessel):
    """Contact twins for the native rolled rim sampled from its steel vertices.

    The source remains visible. Separate sectors confine convex cooking to
    the metal and leave the centre open. Neither the foot nor supports move.
    """
    from pxr import Gf,UsdGeom as G,UsdPhysics as P
    from scipy.spatial import ConvexHull
    source=vessel.GetChild('Silver')
    raw=np.asarray(G.Mesh(source).GetPointsAttr().Get(),float)
    radii=np.linalg.norm(raw[:,:2],axis=1)
    radial,counts=np.unique(np.round(np.column_stack([radii,raw[:,2]]),6),axis=0,return_counts=True)
    rings=[]
    for radius,height in radial[counts==69]:
        pts=raw[(np.abs(radii-radius)<1.e-6)&(np.abs(raw[:,2]-height)<1.e-6)]
        theta=np.mod(np.arctan2(pts[:,1],pts[:,0])+1.e-6,np.pi*2)
        _,ids=np.unique(np.round(theta,5),return_index=True)
        rings.append(pts[ids])
    vertices=np.stack(rings)
    if vertices.shape!=(5,68,3):
        raise ValueError(('unexpected native rolled rim',vertices.shape))
    for i in range(17):
        points=vertices[:,(4*i+np.arange(5))%68,:].reshape(-1,3)
        patch=G.Mesh.Define(stage,vessel.GetPath().AppendChild('RolledRim%d'%i))
        hull=ConvexHull(points)
        faces=[]
        for face,plane in zip(hull.simplices,hull.equations):
            a,b,c=points[face]
            faces.extend(map(int,face if np.cross(b-a,c-a)@plane[:3]>0. else face[::-1]))
        patch.CreatePointsAttr(points.tolist())
        patch.CreateFaceVertexCountsAttr([3]*len(hull.simplices))
        patch.CreateFaceVertexIndicesAttr(faces)
        patch.CreateSubdivisionSchemeAttr('none')
        patch.MakeInvisible()
        patch.GetPrim().SetCustomDataByKey('visibleSource',str(source.GetPath()))
        P.CollisionAPI.Apply(patch.GetPrim())
        P.MeshCollisionAPI.Apply(patch.GetPrim()).CreateApproximationAttr('convexHull')
    if vessel.GetName()=='Casserole':
        for index,sign in ((388,-1.),(389,1.)):
            handle=vessel.GetChild('Proxy'+str(index))
            handle.GetAttribute('xformOp:translate').Set(Gf.Vec3d(sign*.14225,0.,.095))
            handle.GetAttribute('xformOp:scale').Set(Gf.Vec3f(.0245,.089,.019))
