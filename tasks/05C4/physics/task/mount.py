"""Reset-only stage authoring. No Kit import or simulator calls."""
import os
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Gf, Sdf, Vt
import numpy as np
from lens import B, names, MODEL, geometry
ST='/World/Station'
KNIFE=ST+'/knife'
BENCH='/World/cabinetry/p376'
COM=np.array([0.,-.063,.030])
INERTIA=np.array([.00205,.000046,.00204])
FIXED=('board','pan','plate0','plate1','raw','salad','rail')
CAMS={'wide':[.426,0,.012,2.27,.02,-.3,1.],
      'close':[-.464,-.166,.05,.35,.06,-.33,1.],
      'side':[-.464,-.166,.065,.465,.5,-1.,.41],
      'rawView':[.004,-.146,.015,.43,.08,-.63,1.],
      'service':[.191,.191,.025,.754,.055,-.6,1.]}

def camera(stage,name,view):
 if name in names or stage.GetPrimAtPath(ST+"/"+name):raise ValueError("Camera would replace a station prim "+name)
 c=UsdGeom.Camera.Define(stage,ST+'/'+name)
 c.CreateProjectionAttr().Set('orthographic')
 c.CreateHorizontalApertureAttr().Set(10*view[3])
 c.CreateVerticalApertureAttr().Set(10*view[3]*9/16)
 c.CreateClippingRangeAttr().Set((1.60,5.))
 direction=np.array(view[4:]);direction/=np.linalg.norm(direction)
 at=Gf.Vec3d(*view[:3])
 mat=Gf.Matrix4d().SetLookAt(at+Gf.Vec3d(*(2*direction)),at,Gf.Vec3d(0,0,1)).GetInverse()
 op=UsdGeom.Xformable(c).MakeMatrixXform()
 op.Set(mat)
 return c

def configure(stage):
 """Once during composition, before attachment. Keep native cabinetry and hob."""
 if not stage.GetPrimAtPath(BENCH).HasAPI(UsdPhysics.CollisionAPI):raise ValueError('Missing room countertop')
 # A fixed diffuse strip above the service area, in the same station
 # frame for all operations. Its reflection reveals the curved contact line.
 from pxr import UsdLux
 light=UsdLux.RectLight.Define(stage,ST+'/ServiceStrip')
 light.CreateWidthAttr(.56)
 light.CreateHeightAttr(.136)
 light.CreateIntensityAttr(735.)
 light.CreateColorAttr(Gf.Vec3f(1.,.974,.94))
 UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(.19,.53,.61))
 board_finish(stage)
 if not any(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()):
  scene=UsdPhysics.Scene.Define(stage,'/World/TaskPhysics')
  scene.CreateGravityDirectionAttr().Set((0.,0.,-1.));scene.CreateGravityMagnitudeAttr().Set(9.81)
 for n in names:
  p=stage.GetPrimAtPath(ST+'/'+n)
  if n=='knife':
   UsdPhysics.RigidBodyAPI.Apply(p).CreateKinematicEnabledAttr().Set(False)
   m=UsdPhysics.MassAPI.Apply(p)
   m.CreateMassAttr().Set(B[n]['mass'])
   m.CreateCenterOfMassAttr().Set(Gf.Vec3f(*COM.tolist()))
   m.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*INERTIA.tolist()))
   m.CreatePrincipalAxesAttr().Set(Gf.Quatf(1))
  else:
   p.RemoveAPI(UsdPhysics.RigidBodyAPI);p.RemoveAPI(UsdPhysics.MassAPI)
  if n in ('counter','hob'):UsdGeom.Imageable(p).MakeInvisible()
  p.SetCustomDataByKey('owner','physx' if n=='knife' else 'fixture' if n in FIXED else 'material')
  if n in FIXED or n=='knife':
   for child in p.GetChildren():
    if child.GetCustomDataByKey('interface') or not child.IsA(UsdGeom.Mesh):continue
    # Static concave vessel shells. Blade and handle get individual convex pieces.
    if n=='knife' and child.GetName().startswith('steel_') and len(UsdGeom.Mesh(child).GetPointsAttr().Get())<180:continue
    UsdPhysics.CollisionAPI.Apply(child).CreateCollisionEnabledAttr().Set(True)
    UsdPhysics.MeshCollisionAPI.Apply(child).CreateApproximationAttr().Set('convexHull' if n in ('knife','board') else 'none')
 # Use the exact same rest vertices and topology as the contact solver.
 with np.load(Path(__file__).with_name('surface.npz')) as source:
  for j,(n,k,gate) in enumerate(MODEL['info']):
   if k not in ('pin','oyster') and n!='spoon':continue
   prim=UsdGeom.Mesh(stage.GetPrimAtPath(f'{ST}/{n}/{k}_{j}'))
   p,f=geometry(source,j)
   prim.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p[:,:3])))
   prim.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(f),3,'i')))
   prim.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(f.ravel()))
   prim.GetDisplayColorPrimvar().Set(Vt.Vec3fArray.FromNumpy(p[:,3:]**2.2))
   stage.GetPrimAtPath(ST+'/'+n).GetAttribute('xformOp:translate').Set(Gf.Vec3d(*B[n]['p']))
 from tissue import samples
 for i,(colour,fat) in samples().items():
  name,kind,_=MODEL['info'][i]
  mesh=UsdGeom.Mesh(stage.GetPrimAtPath(f'{ST}/{name}/{kind}_{i}'))
  mesh.GetDisplayColorPrimvar().Set(Vt.Vec3fArray.FromNumpy(colour**2.2))
  UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('adiposeFraction',Sdf.ValueTypeNames.FloatArray,'vertex').Set(
   Vt.FloatArray.FromNumpy(fat))
 for k,v in CAMS.items():camera(stage,k,v)
 camera(stage,'TaskView',CAMS['wide'])

def board_finish(stage):
 board=stage.GetPrimAtPath(ST+'/board')
 material=UsdShade.Material.Define(stage,board.GetPath().AppendChild('Acacia'))
 types=Sdf.ValueTypeNames
 def shader(name,kind):
  node=UsdShade.Shader.Define(stage,material.GetPath().AppendChild(name))
  node.CreateIdAttr(kind)
  return node
 surface=shader('Finish','UsdPreviewSurface')
 material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),'surface')
 reader=shader('Coordinates','UsdPrimvarReader_float2')
 reader.CreateInput('varname',types.String).Set('st')
 folder=Path('references/runtime/materials/kitchen_01/texture').resolve()
 for channel,suffix,output,kind in [('diffuseColor','.jpg','rgb',types.Color3f),('roughness','_roughness.png','r',types.Float),('normal','_normal.jpg','rgb',types.Normal3f)]:
  tex=shader(channel,'UsdUVTexture')
  file=folder/('prep_acacia'+suffix)
  if not file.is_file():raise FileNotFoundError(file)
  relative=os.path.relpath(file,Path(stage.GetRootLayer().realPath).parent)
  tex.CreateInput('file',types.Asset).Set(Sdf.AssetPath(relative))
  tex.CreateInput('sourceColorSpace',types.Token).Set('sRGB' if channel=='diffuseColor' else 'raw')
  tex.CreateInput('st',types.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
  if channel=='normal':
   tex.CreateInput('scale',types.Float4).Set(Gf.Vec4f(2,2,2,1))
   tex.CreateInput('bias',types.Float4).Set(Gf.Vec4f(-1,-1,-1,0))
  surface.CreateInput(channel,kind).ConnectToSource(tex.ConnectableAPI(),output)
 for prim in board.GetChildren():
  if not prim.IsA(UsdGeom.Mesh):continue
  points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
  # Unwrap the shallow rounded edge continuously from the top.
  edge=np.clip((np.abs(points[:,:2])/[.2305,.151]-.88)/.12,0,1)
  uv=(points[:,:2]+edge*(.013-points[:,2:3])*np.sign(points[:,:2]))/[.52,.345]+.5
  UsdGeom.PrimvarsAPI(prim).CreatePrimvar('st',types.TexCoord2fArray,'vertex').Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv,'f')))
  UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

def prepare(stage):
 """Host call before attach. Isaac provides PhysxSchema."""
 from pxr import PhysxSchema
 p=stage.GetPrimAtPath(KNIFE)
 if not p or not p.HasAPI(UsdPhysics.RigidBodyAPI) or UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get():
  raise RuntimeError('Compose the live stage before prepare')
 with Usd.EditContext(stage,stage.GetSessionLayer()):
  PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.)
  for child in list(p.GetChildren())+list(stage.GetPrimAtPath(ST+'/board').GetChildren()):
   if child.HasAPI(UsdPhysics.CollisionAPI):
    c=PhysxSchema.PhysxCollisionAPI.Apply(child)
    c.CreateContactOffsetAttr().Set(.0006);c.CreateRestOffsetAttr().Set(0.)
 return KNIFE
