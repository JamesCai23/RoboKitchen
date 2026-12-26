"""Volume-based visual readout of measured wiping and ballistic dosing.

This module cannot set a food pose or emit an evaluation event. Oil is
integrated on the actual pan floor. Its thickness is too small for a separate
collision hull. The departing charge uses gravity and the measured release.
"""
from math import pi
import numpy as np
from scipy.spatial.transform import Rotation


class OilFootprint:
    def __init__(self):
        a=np.linspace(-.086,.086,101)
        self.grain=a[1]-a[0]
        x,y=np.meshgrid(a,a)
        self.xy=np.c_[x.ravel(),y.ravel()]
        self.inside=np.linalg.norm(self.xy,axis=1)<.086
        index=np.arange(x.size).reshape(x.shape)
        m,n,k,l=(z.ravel() for z in (index[:-1,:-1],index[:-1,1:],index[1:,:-1],index[1:,1:]))
        self.faces=np.vstack([np.c_[m,n,l],np.c_[m,l,k]])
        self.depth=np.zeros(len(self.xy))
        self.g=0.
        self.visible_g=0.
        self.updated=False

    def deposit(self,row,total_g):
        if total_g<=self.g+1.e-9:
            return
        P=Rotation.from_quat(row['tools']['Crepe']['quat']).as_matrix()
        p=(np.array(row['pieces'][1]['xyz'])-row['pan_xyz'])@P
        rr=np.linalg.norm(self.xy-p[:2],axis=1)
        # Primary wetted region under the 28 mm paper pad and a capillary
        # fringe. No simulated free surface is asserted by these kernels.
        w=np.exp(-(rr/.022)**4)+.095*np.exp(-(rr/.033)**2)
        w*=self.inside
        self.depth+=(total_g-self.g)*.001/920.*w/(self.grain**2*w.sum())
        self.g=total_g
        self.updated=True

    def geometry(self,z):
        depth=self.depth
        self.visible_g=float(depth.sum()*self.grain**2*920.*1000.)
        if abs(self.visible_g-self.g)>1.e-6:
            raise ValueError('oil surface integral')
        tri=self.faces[depth[self.faces].min(1)>.000005]
        ids,inv=np.unique(tri,return_inverse=True)
        return np.c_[self.xy[ids],depth[ids]+z],inv.reshape(-1,3)


def setup(plan,stage):
    from pxr import UsdShade,UsdGeom,Sdf,Gf
    plan.oil=OilFootprint()
    plan.shine=UsdGeom.Mesh.Define(stage,'/World/Crepe/ENPanOil')
    plan.shine.CreateSubdivisionSchemeAttr().Set('none')
    plan.shine.CreateDoubleSidedAttr().Set(True)
    plan.shine.MakeInvisible()
    mat=UsdShade.Material.Define(stage,'/World/ENPanSheen')
    sh=UsdShade.Shader.Define(stage,'/World/ENPanSheen/Shader')
    sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.047,.035,.018))
    sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.085)
    sh.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(.42)
    sh.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.46)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI.Apply(plan.shine.GetPrim()).Bind(mat)
    plan.in_air=UsdGeom.Mesh.Define(stage,'/World/ENMeasure/ENPour')
    plan.in_air.CreateSubdivisionSchemeAttr().Set('none')
    plan.in_air.CreateDoubleSidedAttr().Set(True)
    plan.in_air.CreateDisplayColorPrimvar('vertex')
    plan.in_air.MakeInvisible()
    plan.in_air_visible=False


def falling(packet,now):
    """Metric ellipsoid for a coherent charge with volume m/rho."""
    from robokitchen.english.cook.bridge.mesh import _surface
    from .batter import DENSITY
    dt=now-packet['release_s']
    center=np.asarray(packet['origin'])+dt*packet['v']-[0.,0.,4.905*dt**2]
    v=sum(packet['g'])*.001/DENSITY
    r=(v*3/(4*pi))**(1/3)
    stretch=min(1.66,1.+dt*4.)
    theta=np.linspace(-1.564,1.564,24)[:,None]
    a=np.arange(48)[None,:]*2*pi/48.
    contour=np.cos(theta)*r/stretch**.5
    x,y=contour*np.cos(a),contour*np.sin(a)
    z=np.sin(theta)*r*stretch*np.ones_like(x)
    verts,tri=_surface(np.stack([x,y,z],axis=2))
    return verts+center,tri,v


def draw(plan,t):
    from ..surface import upload
    oil=plan.oil
    if oil.updated:
        v,f=oil.geometry(t.floor)
        if len(f):
            plan.shine.MakeVisible()
            upload(plan.shine,v,f,np.tile([.047,.035,.018],(len(v),1)))
            oil.updated=False
    airborne=plan.process.batter.flight
    if not airborne:
        if plan.in_air_visible:
            plan.in_air.MakeInvisible()
            plan.in_air_visible=False
        return dict(oil_g=oil.visible_g,airborne_ml=0.)
    if not plan.in_air_visible:
        plan.in_air.MakeVisible()
        plan.in_air_visible=True
    v,f,volume=falling(airborne,t.row['t'])
    p,r=t.k.read('ENMeasure')
    upload(plan.in_air,(v-p)@r,f,np.tile([.99,.826,.53],(len(v),1)))
    return dict(oil_g=oil.visible_g,airborne_ml=float(volume*1.e6))
