"""Guarded Isaac runtime. Use payload/run.sh through the assigned RAM launcher."""
import os,sys,time,wave,json,traceback
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from .physics import V,dump,jsoncast
from .surface import build
from .sensors import Sound
clock=time.monotonic
NAMES=['LeftGas','RightGas','BakeDial','BakeDoor']
MATERIALS={'melt':(.166,.0),'metal':(.235,.84),'wet':(.24,.0),'glaze':(.29,.03),'dry':(.52,.0),'crumb':(.67,0.)}
MATERIALS['compote']=(.135,0.)
def vec(x):
 from pxr import Vt
 return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x,dtype='f'))
def ints(x):
 from pxr import Vt
 return Vt.IntArray.FromNumpy(np.ascontiguousarray(x,dtype='i'))
def define(s,b):
 from pxr import UsdGeom as G,UsdPhysics as P,Gf,UsdShade as S,Sdf
 from pxr import Vt
 G.SetStageMetersPerUnit(s,1.);G.SetStageUpAxis(s,G.Tokens.z)
 removed=['Braiser','Saute','Carafe','Oil','OliveTurner','SpeedOven','Cornsilk','MilkPan']
 for n in removed:s.GetPrimAtPath('/World/'+n).SetActive(False)
 scene=P.Scene.Define(s,'/World/physics')
 scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
 drive={}
 for name in NAMES:
  joint=s.GetPrimAtPath('/World/'+name+'/actuator')
  assert joint
  a=P.DriveAPI.Apply(joint,'angular')
  a.CreateMaxForceAttr(48. if name=='BakeDoor' else 9.)
  a.CreateStiffnessAttr(21. if name=='BakeDoor' else 1.2)
  a.CreateDampingAttr(2.1 if name=='BakeDoor' else .065)
  a.CreateTargetVelocityAttr(0.)
  drive[name]=a.CreateTargetPositionAttr(0.)
 # Spring force transducers. Hidden inertial sliders in the support under each station.
 for i,k in enumerate(('fruit','butter','tin','board')):
  p=b.b[k].home.copy();p[2]-=.019
  node=G.Xform.Define(s,'/World/LoadCell'+str(i));node.AddTranslateOp().Set(Gf.Vec3d(*p.tolist()))
  P.RigidBodyAPI.Apply(node.GetPrim())
  m=P.MassAPI.Apply(node.GetPrim());m.CreateMassAttr(.16);m.CreateDiagonalInertiaAttr(Gf.Vec3f(.0005))
  m.CreateCenterOfMassAttr(Gf.Vec3f(0.));m.CreatePrincipalAxesAttr(Gf.Quatf(1.0))
  j=P.PrismaticJoint.Define(s,node.GetPath().AppendChild('sensing'))
  j.CreateAxisAttr('Z');j.CreateBody1Rel().SetTargets([node.GetPath()])
  j.CreateLocalPos0Attr(Gf.Vec3f(*p.tolist()));j.CreateLocalPos1Attr(Gf.Vec3f(0.))
  j.CreateLowerLimitAttr(-.012);j.CreateUpperLimitAttr(.003)
  d=P.DriveAPI.Apply(j.GetPrim(),'linear');d.CreateTargetPositionAttr(0.)
  d.CreateTargetVelocityAttr(0.);d.CreateMaxForceAttr(200.);d.CreateStiffnessAttr(9000.);d.CreateDampingAttr(68.)
 meshes={}
 for name,(rough,metal) in MATERIALS.items():
  base='/World/Blondie_'+name
  mat=S.Material.Define(s,base+'_material')
  shader=S.Shader.Define(s,base+'_material/surface');shader.CreateIdAttr('UsdPreviewSurface')
  reader=S.Shader.Define(s,base+'_material/color');reader.CreateIdAttr('UsdPrimvarReader_float3')
  reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
  reader.CreateOutput('result',Sdf.ValueTypeNames.Float3)
  shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(),'result')
  shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
  shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
  shader.CreateOutput('surface',Sdf.ValueTypeNames.Token)
  mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
  g=G.Mesh.Define(s,base);g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True)
  S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
  pv=g.CreateDisplayColorPrimvar('vertex')
  meshes[name]=(g.CreateVisibilityAttr(),g.CreatePointsAttr(),g.CreateExtentAttr(),g.CreateFaceVertexCountsAttr(),g.CreateFaceVertexIndicesAttr(),pv)
 cam=G.Camera.Define(s,'/World/BenchCamera')
 cam.CreateHorizontalApertureAttr(36.);cam.CreateVerticalApertureAttr(20.25)
 cam.CreateClippingRangeAttr((.008,40.));cam.CreateFocalLengthAttr(36.)
 return meshes,drive,cam,cam.AddTransformOp(),removed
def update(meshes,geom,prev):
 from pxr import Vt,Sdf
 with Sdf.ChangeBlock():
  for key,(vis,point,extent,count,indices,color) in meshes.items():
   old=prev.get(key)
   if key not in geom:
    if not prev or old is not None:vis.Set('invisible')
    continue
   p,f,c,t,i=geom[key]
   if old is None:vis.Set('inherited')
   if old is None or not np.array_equal(p,old[0]):
    point.Set(vec(p))
    # Extents are axis-aligned, independent of the current camera.
    extent.Set(vec([[a.min() for a in p.T],[a.max() for a in p.T]]))
   if old is None or len(f)!=len(old[1]):count.Set(Vt.IntArray(len(f),3))
   if old is None or not np.array_equal(f,old[1]):indices.Set(ints(f.ravel()))
   if old is None or not np.array_equal(c,old[2]):color.Set(vec(c))

# Each old window had exactly half as many captures as controls. Even
# submillisecond pacing and finalization made its wall rate slightly below
# 10 Hz, so every original interval is affected under the wall criterion.
REPAIR_WINDOWS=frozenset("""
 reset stalks butter_raw reserve_raw separate sticks_pour reduce dye_pour
 ruby melt sift grease eggs_pour beat chop chop_pour fold growing jam
 teaspoon cream marble marbled oven_in set cooled_tin molten ribbon
 remainder zigzag cut pinch inside release detail
""".split())
