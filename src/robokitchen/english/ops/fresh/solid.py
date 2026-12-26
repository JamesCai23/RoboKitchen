"""Metric convex proxy surfaces from actual produce profiles, before physics setup."""
from __future__ import annotations
import math
import numpy as np


def hull(stage,root,name,pts):
    """Watertight hull of profile supports. Keep all cardinal extrema and
    additional oblique directions. No axis-aligned enclosure is substituted.
    """
    from pxr import UsdPhysics as P,UsdGeom as G
    from scipy.spatial import ConvexHull
    from .visual import Surface
    pts=np.asarray(pts,dtype=float)
    if len(pts)>184:
        j=np.arange(132)
        angle=2.399963*j
        z=(j+.5)/len(j)*2.-1.
        length=np.sqrt(1-z*z)
        n=np.vstack((np.eye(3),-np.eye(3),np.column_stack((np.cos(angle)*length,np.sin(angle)*length,z))))
        pts=pts[np.unique(np.argmax(pts@n.T,axis=0))]
    # Work in millimetres to avoid loss of precision on thin local faces.
    cvx=ConvexHull(pts*1000.)
    faces=cvx.simplices.copy()
    a,b,c=np.moveaxis(pts[faces],1,0)
    flipped=(np.cross(b-a,c-a)*cvx.equations[:,:3]).sum(axis=1)<0.
    faces[flipped]=faces[flipped,::-1]
    m=Surface()
    m.pts=pts.tolist()
    m.faces=faces.tolist()
    m.colours=[(.2,.2,.2)]*len(pts)
    out=m.emit(stage,root,name)
    out.MakeInvisible()
    P.CollisionAPI.Apply(out.GetPrim()).CreateCollisionEnabledAttr(True)
    P.MeshCollisionAPI.Apply(out.GetPrim()).CreateApproximationAttr('convexHull')
    return out


def skin_hull(stage,root,child,xlim=None,shrink=.999):
    from pxr import UsdGeom as G
    points=np.array(G.Mesh(root.GetChild(child)).GetPointsAttr().Get(),dtype=float)
    if xlim is not None:
        points[:,0]=np.clip(points[:,0],*xlim)
    return hull(stage,root,'Contact_'+child,points*shrink)


def coin(stage,root,p):
    x,y,z=p.size
    h=x*.5-.00022
    # Actual cut edges are circular. A small bearing facet at the crown
    # and heel limits premature rolling of the pre-scored sections.
    pts=[]
    for u in np.linspace(-1.,1.,5):
        r=1.
        if p.form=='end':
            outer=p.shape[0]
            r=1.-.35*max(0.,(.5+(.5 if outer>=0 else -.5)*u))**2
        for j in range(28):
            a=math.tau*(j+.5)/28
            pts.append((u*h,r*y*.5*math.cos(a),r*z*.5*math.sin(a)))
    hull(stage,root,'RoundHull',pts)


def tomato(stage,root,part):
    side=part.shape[0]
    # One flattened meridional face for the measured seed cut, a curved
    # skin and a small shoulder facet to keep the two halves on the board.
    pts=[]
    for u in np.linspace(0.,math.pi*.5,6):
        for a in np.arange(16)*math.tau/16:
            x=side*(.0136*math.sin(u)-.00674)
            pts.append((x,.013*math.cos(u)*math.cos(a),.013*math.cos(u)*math.sin(a)))
    hull(stage,root,'HalfProfile',pts)
