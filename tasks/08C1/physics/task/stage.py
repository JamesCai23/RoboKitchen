"""Session layer writer, no post-reset rigid body transforms."""
from pxr import UsdGeom as U,UsdPhysics as P,UsdShade as M, Sdf,Gf,Vt
from .shapes import Surface,base
from .cook import BEAMS,stations,A
import numpy as np
from pathlib import Path
import ctypes as ct
_compare=ct.CDLL(None).memcmp
_compare.argtypes=ct.c_void_p,ct.c_void_p,ct.c_size_t
_compare.restype=ct.c_int

def changed(a,b):
    # LiveSurface emits contiguous typed arrays. Compare the USD payload
    # directly without allocating a dense boolean temporary.
    return a is not b and (a.shape!=b.shape or a.dtype!=b.dtype or
                           _compare(a.ctypes.data,b.ctypes.data,a.nbytes)!=0)

ROOT=Path(__file__).resolve().parents[3]
KITCHEN=ROOT/'references/runtime/scenes/kitchen_08/scene.usda'
removed=['Braiser','Saute','Cornsilk','MilkPan','Carafe','Oil','OliveTurner']
def vec3(x):return Gf.Vec3f(*map(float,x))
def vecs(x):return Vt.Vec3fArray.FromBuffer(np.ascontiguousarray(x,dtype=np.float32).ravel())
def ints(x):return Vt.IntArray.FromNumpy(np.ascontiguousarray(x,dtype=np.int32).ravel())
class Scene:
    def __init__(self,stage,s):
        self.stage=stage
        for k in removed:
            p=stage.GetPrimAtPath('/World/'+k)
            if p:p.SetActive(False)
        ps=P.Scene.Define(stage,'/World/physics')
        ps.CreateGravityDirectionAttr((0,0,-1))
        ps.CreateGravityMagnitudeAttr(9.81)
        for j,k in enumerate(BEAMS):
            x=U.Xform.Define(stage,'/World/KG_'+k)
            x.AddTranslateOp().Set(Gf.Vec3d(*map(float,s.s.x[j])))
            x.AddOrientOp().Set(Gf.Quatf(1))
            p=x.GetPrim()
            P.RigidBodyAPI.Apply(p).CreateRigidBodyEnabledAttr(True)
            m=P.MassAPI.Apply(p)
            m.CreateMassAttr(float(s.s.m[j,0]))
            m.CreateCenterOfMassAttr((0,0,0))
            m.CreateDiagonalInertiaAttr((.007,.007,.012))
            marker=U.Sphere.Define(stage,str(p.GetPath())+'/hub')
            marker.CreateRadiusAttr(.0014)
            marker.CreateVisibilityAttr('invisible')
            P.CollisionAPI.Apply(marker.GetPrim()).CreateCollisionEnabledAttr(True)
        self.cam=U.Camera.Define(stage,'/World/CookLens')
        self.cam.CreateHorizontalApertureAttr(36.)
        self.cam.CreateVerticalApertureAttr(20.25)
        self.cam.CreateClippingRangeAttr((.009,14.))
        self.cam.CreateFocalLengthAttr(34.)
        self.op=self.cam.AddTransformOp()
        self.obj={}
        self.cache={}
        self.fields={}
        self.authored={}
        self.triangle_counts={}
        self.visible=set()
        self.last_fire=[None,None]
        self.materials={}
        self.shaders={}
        self.focal=None
        self.write(s)
        # Bind the existing shaders to the prim paths that otherwise first
        # compose during utensil changes. No points, poses or faces are
        # supplied until the corresponding material actually reaches them.
        for name in ('wood__server','steel__server','wet__onion_rice',
                     'leaf__parsley_rice','leaf__fresh_coriander_rice','wet__jet_parsley'):
            if name not in self.obj:
                self.create(name)
                self.obj[name][0].Set('invisible')
        from .lens import lens
        self.aim(lens('wide',0))
    def aim(self,cal):
        focal=cal['fx']
        if focal!=self.focal:
            self.cam.GetFocalLengthAttr().Set(focal/32.)
            self.focal=focal
        r,u,f=cal['basis']
        mat=Gf.Matrix4d(1.)
        for i,v in enumerate((r,u,-f,cal['eye'])):mat.SetRow(i,Gf.Vec4d(*map(float,v),float(i==3)))
        self.op.Set(mat)
        self.cal=cal
    def shader(self,k):
        stage=self.stage
        mat=M.Material.Define(stage,'/World/KMaterials/'+k)
        sh=M.Shader.Define(stage,str(mat.GetPath())+'/surface')
        sh.CreateIdAttr('UsdPreviewSurface')
        rd=M.Shader.Define(stage,str(mat.GetPath())+'/reader')
        rd.CreateIdAttr('UsdPrimvarReader_float3')
        rd.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
        rd.CreateOutput('result',Sdf.ValueTypeNames.Float3)
        sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(rd.ConnectableAPI(),'result')
        for key,val in zip(['roughness','metallic','opacity'],base(k)):
            sh.CreateInput(key,Sdf.ValueTypeNames.Float).Set(float(val))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
        self.shaders[k]=(mat,sh)

    def create(self,k):
        family=k.partition('__')[0]
        if family not in self.shaders:self.shader(family)
        mat,sh=self.shaders[family]
        mesh=U.Mesh.Define(self.stage,'/World/Kedgeree/'+k)
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(True)
        M.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        rgb=mesh.CreateDisplayColorPrimvar(U.Tokens.vertex)
        self.obj[k]=(mesh.GetVisibilityAttr(),mesh.GetPointsAttr(),mesh.GetExtentAttr(),
                     mesh.GetFaceVertexCountsAttr(),mesh.GetFaceVertexIndicesAttr(),rgb)
    def reaim(self,cal):
        # The preparation and opening are two draws of the same unchanged
        # control state. Only the camera has moved since the first draw.
        with Sdf.ChangeBlock():
            self.aim(cal)

    def write(self,s,cal=None):
        from .fast import LiveSurface
        data=LiveSurface(s,self.cache)
        self.names=data.names.copy()
        fresh=dict(data.meshes(split=True))
        for k in fresh:
            if k not in self.obj:self.create(k)
        # New prim definitions must compose before the batch. Publish all
        # per-frame edits, including the exact camera, as one USD notice.
        with Sdf.ChangeBlock():
            if cal is not None:self.aim(cal)
            for i,w in enumerate([s.heat.power[0]+s.heat.power[2],s.heat.power[1]]):
                if self.last_fire[i]!=bool(w):
                    self.stage.GetPrimAtPath('/World/Burn'+str(i)).GetAttribute('visibility').Set('inherited' if w else 'invisible')
                    self.last_fire[i]=bool(w)
            for family,name,value in (('white','opacity',.26+.74*s.heat.albumen),
                                      ('muscle','roughness',.19+.21*s.heat.flake)):
                value=float(np.float32(value))
                if family in self.shaders and self.materials.get(family)!=value:
                    self.shaders[family][1].GetInput(name).Set(value)
                    self.materials[family]=value
            for k,(p,f,c,t,i,ext) in fresh.items():
                visibility,points,bounds,counts,indices,rgb=self.obj[k]
                prev=self.authored.get(k)
                if k not in self.visible:visibility.Set('inherited')
                if prev is None or changed(p,prev[0]):
                    points.Set(vecs(p))
                    if prev is None or changed(ext,prev[3]):bounds.Set(vecs(ext))
                if prev is None or changed(f,prev[1]):
                    if prev is None or len(f)!=len(prev[1]):
                        n=len(f)
                        if n not in self.triangle_counts:
                            self.triangle_counts[n]=ints(np.full(n,3,'i'))
                        counts.Set(self.triangle_counts[n])
                    indices.Set(ints(f))
                if prev is None or changed(c,prev[2]):rgb.Set(vecs(c))
                self.authored[k]=(p,f,c,ext)
            for k in self.visible-fresh.keys():self.obj[k][0].Set('invisible')
        self.visible=set(fresh)
        self.fields=fresh
