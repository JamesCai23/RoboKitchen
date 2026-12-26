"""Measured mouth placement, gravity drainage and local cup observations.

This is a cup inventory, with the water weight loaded through the existing
bounded grip while held. Galley's native water ledger separately measures the
faucet. Basin level and drain plumbing are not coupled to these glass films.
"""
from __future__ import annotations
import math
import numpy as np

R=.032
BOTTOM=.006
TOP=.104
MAX=math.pi*R*R*(TOP-BOTTOM)*1.e6
TIP=(-.452,.444,1.014)
DRAIN=.709
# Gauss-Legendre integration of a tilted cylinder cut by a horizontal plane.
X,W=np.polynomial.legendre.leggauss(48)
CHORD=2.*np.sqrt(1.-X*X)*R*R*W


def capacity(upright):
    if upright<=0.:
        return 0.
    if upright>=1.:
        return MAX
    tangent=math.sqrt(1-upright**2)/upright
    h=np.maximum(0.,TOP-BOTTOM-(1.-X)*R*tangent)
    return min(MAX,float(CHORD@h)*1.e6)


def under_jet(p,Q):
    mouth=np.asarray(p)+np.asarray(Q)[:,2]*TOP
    return Q[2][2]>.95 and math.dist(mouth[:2],TIP[:2])<.028 and DRAIN<mouth[2]<TIP[2]


def pour(p,Q,rate,ml):
    """Cup input and output in ml over one 50 ms observation interval."""
    qin=.05*rate if under_jet(p,Q) else 0.
    volume=ml+qin
    qout=min(max(volume-capacity(Q[2][2]),0.),.05*320.)
    return qin,qout


def build(stage,names):
    from ..services import liquid
    from ..services.bodies import shape
    from pxr import UsdGeom as G,UsdShade
    mat=liquid.material(stage,'WashWater',(.458,.586,.622),.51)
    glass=liquid.material(stage,'ThinWall',(.737,.801,.817),.27)
    result={}
    for n in names:
        p=stage.GetPrimAtPath('/World/'+n)
        for part in p.GetChildren():
            if part.GetName().startswith('rim'):
                UsdShade.MaterialBindingAPI.Apply(part).Bind(glass)
        marks=[]
        for i in range(15):
            theta=2*math.pi*i/15.
            radius=.030 if i<11 else .014
            z=.011+.023*(i%3) if i<11 else .007
            marks.append(shape(stage,p,'residue%d'%i,(radius*math.cos(theta),radius*math.sin(theta),z),
                       (.003,.011+.002*(i%3),.007 if i<11 else .0015),(.489,.201,.048),angle=theta,contact=False))
        meshes=[]
        for path in (str(p.GetPath())+'/rinsePool','/World/'+n+'Return'):
            # Dry at reset. Allocate the optical surface at first actual
            # flow, so the empty cup has neither liquid nor an empty mesh.
            meshes.append(dict(stage=stage,path=path,material=mat,mesh=None))
        result[n]=(marks,*meshes)
    return result


def surface(slot,geometry):
    obj=slot['mesh']
    if geometry is None:
        if obj is not None:
            obj.MakeInvisible()
        return
    if obj is None:
        from pxr import Usd,UsdGeom as G,UsdShade
        stage=slot['stage']
        with Usd.EditContext(stage,stage.GetSessionLayer()):
            obj=G.Mesh.Define(stage,slot['path'])
            obj.CreateDoubleSidedAttr(True)
            obj.CreateSubdivisionSchemeAttr('none')
            UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(slot['material'])
            slot['mesh']=obj
    pts,faces=geometry[:2]
    obj.GetPointsAttr().Set(pts.tolist())
    obj.GetFaceVertexCountsAttr().Set([3]*len(faces))
    obj.GetFaceVertexIndicesAttr().Set(faces.flatten().tolist())
    obj.GetExtentAttr().Set([tuple(pts.min(axis=0)),tuple(pts.max(axis=0))])
    obj.MakeVisible()


def publish(items,row):
    from ..services import liquid
    m=row['metrics']
    for n,(marks,pool,jet) in items.items():
        v=m['glass_water_ml'][n]
        q=m['glass_exit_ml_s'][n]
        ratio=m['glass_soil_g'][n]/.32
        for i,d in enumerate(marks):
            d.MakeVisible() if i<round(len(marks)*ratio) else d.MakeInvisible()
        pos=np.asarray(row['xyz_m'][n])
        rot=np.asarray(row['rot'][n])
        hull=liquid.vessel(R,R,BOTTOM,TOP,n=32)
        surface(pool,liquid.surface(hull,rot,v))
        start=liquid.lowest(pos,rot,R,TOP)
        surface(jet,liquid.stream(start,DRAIN,q,rot[:2,2]*.056))
