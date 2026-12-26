"""Segmented contact for the original steamers and saute pan.

Only the visible bead vertices are used. All added shapes are children of the
existing body in the session layer. Each sector spans a single interval of
the source azimuth grid so no convex hull bridges the mouth or hanging eye.
"""
from __future__ import annotations
import numpy as np


def _sections(source):
    from pxr import UsdGeom as G
    mesh=G.Mesh(source)
    points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
    ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    if points.shape==(560,3) and tuple(ids[:4])==(0,10,11,1):
        # Steamers have 56 sections and a periodic ten-sided wire.
        rings=points.reshape(56,10,3)
    elif points.shape==(400,3) and tuple(ids[:4])==(0,1,41,40):
        # The saute vessel uses duplicate end rows and end columns.
        grid=points.reshape(10,40,3)
        if not (np.allclose(grid[0],grid[-1],atol=1.e-7) and
                np.allclose(grid[:,0],grid[:,-1],atol=1.e-7)):
            raise ValueError('Open bead seam at '+str(source.GetPath()))
        rings=grid[:-1,:-1].swapaxes(0,1)
    else:
        raise ValueError('Unknown bead topology at '+str(source.GetPath()))
    if not np.isfinite(rings).all():
        raise ValueError('Non-finite ring coordinates')
    return rings


def _patch(stage,path,source,vertices):
    from pxr import Gf,UsdGeom as G,UsdPhysics as P
    from scipy.spatial import ConvexHull
    # Recenter each few-millimetre piece before convex cooking. This also
    # avoids single-precision loss on the off-axis handle-end eye.
    center=vertices.mean(axis=0)
    local=vertices-center
    hull=ConvexHull(local*1000.)
    faces=hull.simplices.copy()
    a,b,c=np.moveaxis(local[faces],1,0)
    flip=(np.cross(b-a,c-a)*hull.equations[:,:3]).sum(axis=1)<0.
    faces[flip]=faces[flip,::-1]
    patch=G.Mesh.Define(stage,path)
    patch.AddTranslateOp().Set(Gf.Vec3d(*center))
    patch.CreatePointsAttr(local.tolist())
    patch.CreateFaceVertexCountsAttr([3]*len(faces))
    patch.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    patch.CreateSubdivisionSchemeAttr('none')
    patch.MakeInvisible()
    node=patch.GetPrim()
    node.SetCustomDataByKey('visibleSource',str(source.GetPath()))
    P.CollisionAPI.Apply(node).CreateCollisionEnabledAttr(True)
    P.MeshCollisionAPI.Apply(node).CreateApproximationAttr('convexHull')


def add(stage,vessel):
    """Add real local rim sectors once and return all of their prim paths."""
    from pxr import UsdGeom as G,UsdPhysics as P
    if vessel.GetName() in ('Steamer0','Steamer1'):
        names=(('Lower','lower/bead'),('Rolled','rolled/bead'),('Rim','rim/bead'))
    elif vessel.GetName()=='Saute':
        names=(('Rim','Bead_003'),('Eye','Bead_028'))
    else:
        raise ValueError('Unsupported vessel '+str(vessel.GetPath()))
    xforms=G.XformCache()
    todo=[]
    for label,name in names:
        source=stage.GetPrimAtPath(vessel.GetPath().AppendPath(name))
        if not source or not source.IsA(G.Mesh) or source.HasAPI(P.CollisionAPI):
            raise ValueError('Missing or collidable source '+name)
        raw=_sections(source)
        transform,reset=xforms.ComputeRelativeTransform(source,vessel)
        if reset:
            raise ValueError('Bead does not follow its vessel')
        matrix=np.asarray(transform)
        points=raw@matrix[:3,:3]+matrix[3,:3]
        for i,first in enumerate(points):
            block=np.vstack((first,points[(i+1)%len(points)]))
            path=vessel.GetPath().AppendChild('Steel'+label+'%02d'%i)
            todo.append((path,source,block))
    for path,source,block in todo:
        current=stage.GetPrimAtPath(path)
        if current:
            if (current.GetCustomDataByKey('visibleSource')!=str(source.GetPath()) or
                not current.HasAPI(P.CollisionAPI)):
                raise ValueError('Occupied steel contact path '+str(path))
            continue
        _patch(stage,path,source,block)
    return [path for path,_,_ in todo]
