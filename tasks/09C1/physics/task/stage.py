from .sensing import *
from .film import bounds
# Import this module only after Kit startup, or in USD-only authoring Python.
from pxr import Gf,Usd,UsdGeom,UsdPhysics,UsdShade,Vt,Sdf,UsdLux
bodies=['Pan','BowlA','BowlB','Well']
paths=['/World/Batch/'+s for s in bodies]
source=ROOT.parent/'references/runtime/scenes/kitchen_09/scene.usda'
def v3(a):return Gf.Vec3d(*map(float,a))
def cube(s,name,pos,size):
 q=UsdGeom.Cube.Define(s,name)
 q.CreateSizeAttr(1.);q.AddTranslateOp().Set(v3(pos));q.AddScaleOp().Set(Gf.Vec3f(*map(float,size)))
 q.CreateVisibilityAttr('invisible');UsdPhysics.CollisionAPI.Apply(q.GetPrim())
 return q.GetPrim()
def setup(stage,native=True):
 stage.SetEditTarget(stage.GetSessionLayer())
 # Keep the actual block and its collision. Clear only the flowers and potted herbs from it.
 for key in ('Fleur','Herbs'):stage.GetPrimAtPath('/World/'+key).SetActive(False)
 for prim in list(stage.Traverse()):
  if prim.HasAPI(UsdPhysics.RigidBodyAPI):
   UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr().Set(False)
  if prim.IsA(UsdPhysics.Joint):UsdPhysics.Joint(prim).CreateJointEnabledAttr().Set(False)
 sc=UsdPhysics.Scene.Define(stage,'/World/physics')
 sc.CreateGravityMagnitudeAttr(9.81);sc.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
 if native:
  from pxr import PhysxSchema
  iface=PhysxSchema.PhysxSceneAPI.Apply(sc.GetPrim());iface.CreateEnableGPUDynamicsAttr(False)
  iface.CreateBroadphaseTypeAttr('MBP');iface.CreateSolverTypeAttr('TGS')
 UsdGeom.Xform.Define(stage,'/World/Batch')
 cube(stage,'/World/InductionPad',origin+[0,0,.018],[.305,.34,.036])
 for j,path in enumerate(paths):
  xf=UsdGeom.Xform.Define(stage,path);xf.AddTranslateOp().Set(v3(origin+sites[j]))
  xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Quatf(1.))
  pr=xf.GetPrim()
  size=[.155,.087,.087,.062][j]
  foot=cube(stage,path+'/Sole',[0,0,.003],[size,size,.006])
  UsdPhysics.RigidBodyAPI.Apply(pr);UsdPhysics.MassAPI.Apply(pr).CreateMassAttr(float(tares[j]))
  if native:
   rig=PhysxSchema.PhysxRigidBodyAPI.Apply(pr)
   # Scale pans on vertical guides. Only vertical reactions are free.
   pr.CreateAttribute('physxRigidBody:lockedPosAxis',Sdf.ValueTypeNames.Int,False).Set(3)
   pr.CreateAttribute('physxRigidBody:lockedRotAxis',Sdf.ValueTypeNames.Int,False).Set(7)
   # 16 TGS position iterations at 60 Hz retain the 960/s iteration
   # budget of 4 at 240 Hz on the four vertical guides.
   rig.CreateSolverPositionIterationCountAttr(16)
   rig.CreateSolverVelocityIterationCountAttr(4)
   rig.CreateSleepThresholdAttr(0.)
   PhysxSchema.PhysxContactReportAPI.Apply(pr).CreateThresholdAttr(0.)
   coll=PhysxSchema.PhysxCollisionAPI.Apply(foot);coll.CreateContactOffsetAttr(.0008);coll.CreateRestOffsetAttr(0.)
 # A narrow work light opposite service gives a resolvable reflection
 # off the oil and starch. Keep the kitchen's existing area lights.
 lamp=UsdLux.RectLight.Define(stage,'/World/ServiceStrip')
 lamp.CreateWidthAttr(.33);lamp.CreateHeightAttr(.064)
 lamp.CreateIntensityAttr(26000.)
 lamp.CreateColorAttr(Gf.Vec3f(1.,.965,.916))
 lamp.CreateSpecularAttr(1.5);lamp.CreateDiffuseAttr(.24)
 focus=origin+np.array([.444,-.098,.042])
 point=focus+[-.396,.47,.405]
 transform=Gf.Matrix4d(1.).SetLookAt(v3(point),v3(focus),Gf.Vec3d(0,0,1)).GetInverse()
 UsdGeom.Xformable(lamp.GetPrim()).AddTransformOp().Set(transform)
 camera_prim=UsdGeom.Camera.Define(stage,'/World/RecipeLens')
 camera_prim.CreateClippingRangeAttr(Gf.Vec2f(.008,15));camera_prim.CreateHorizontalApertureAttr(36.)
 camera_prim.CreateVerticalApertureAttr(20.25);camera_prim.CreateFocusDistanceAttr(.59)
 camera_prim.CreateFStopAttr(0.)
 op=camera_prim.AddTransformOp()
 return camera_prim,op
def lens(cam,op,key):
 eye,basis,f=camera(key);m=Gf.Matrix4d(1.)
 for i,row in enumerate(basis):m.SetRow(i,Gf.Vec4d(*map(float,row),0.))
 m.SetRow(3,Gf.Vec4d(*map(float,eye+origin),1.));op.Set(m)
 cam.CreateFocalLengthAttr().Set(float(36.*f/1152))
 # Read the composed native USD camera, including the final single precision focal length.
 mat=np.array(cam.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
 return mat[3,:3]-origin,mat[:3,:3],1152*cam.GetFocalLengthAttr().Get()/cam.GetHorizontalApertureAttr().Get()
def unchanged(a,b):
 # Scene.merge guarantees packed arrays. Compare the exact bytes without
 # allocating an elementwise bool mask or scanning beyond the first change.
 if a is b:return True
 if a.shape!=b.shape or a.dtype!=b.dtype:return False
 if a.nbytes<16384 or not (a.flags.c_contiguous and b.flags.c_contiguous):
  return np.array_equal(a,b)
 return renderer().identical(a.ctypes.data,b.ctypes.data,a.nbytes)

def packed(a):
 # Construct a new, private Vt allocation. Its Python export is const
 # (USD arrays in general may be shared). Initialize only the storage
 # of this fresh size-constructed array, before USD or any job sees it.
 vec=a.dtype==np.float32
 cls=Vt.Vec3fArray if vec else Vt.IntArray
 if a.nbytes<8192 or not a.flags.c_contiguous:return cls.FromNumpy(a.ravel())
 assert (vec and a.shape==(len(a),3)) or (not vec and a.dtype==np.int32)
 result=cls(len(a) if vec else a.size)
 dst=np.asarray(result)
 if (dst.dtype!=a.dtype or dst.nbytes!=a.nbytes or not dst.flags.c_contiguous
     or dst.ctypes.data!=np.asarray(result).ctypes.data):
  return cls.FromNumpy(a.ravel())
 ct.memmove(dst.ctypes.data,a.ctypes.data,a.nbytes)
 return result

class SurfaceJobs:
 # Only sealed, single-source meshes may enter here. Keep references to
 # one predecessor at the geometry producer, independent of USD publication.
 def __init__(self,display,a,lens,workers,thermal,heights=True):
  self.display=display
  self.last=getattr(display,'assembled',getattr(display,'_prepared',{}))
  self.jobs={}
  self.can_pan=grams(a.tools['scoop'].a)<=.00001 and all(a.source[id(q)][0]!='scoop' for _,_,q,_ in a.air)
  self.lens=lens;self.workers=workers;self.thermal=thermal;self.heights=heights
 def __call__(self,kind,j,part):
  if (not j and not self.can_pan) or len(part[1])<60000:return
  name=kind+'_'+str(j) if j else kind
  p,f,c,t,ids=part
  assert p.dtype==c.dtype==t.dtype==np.float32 and f.dtype==np.int32
  np.clip(c,.001,1,out=c)
  sensor=self.display.sensor
  def values():
   old=self.last.get(name)
   new=old is None or not len(old[1])
   changed=new or not unchanged(old[0],p)
   faces=new or not unchanged(old[1],f)
   attrs=[]
   if changed:attrs.extend(((0,packed(p)),(1,Vt.Vec3fArray.FromNumpy(bounds(p)))))
   if faces:
    attrs.append((2,packed(f)))
    if new or len(old[1])!=len(f):attrs.append((3,Vt.IntArray(len(f),3)))
   if changed or faces:attrs.append((4,packed(sensor.normals(p,f))))
   if new or not unchanged(old[2],c):attrs.append((5,packed(c)))
   if new:attrs.append((6,'inherited'))
   return attrs
  self.jobs[name]=(part,self.workers.submit(values),
                   self.thermal.submit(sensor.tile,[part],self.lens,self.heights))
 def seal(self,scene):
  for name,(part,_,_) in self.jobs.items():
   assert all(x is y for x,y in zip(scene[name],part))
  self.display.assembled=scene
  return self.jobs

class Display:
 def __init__(self,stage,sensor):
  self.s=stage;self.sensor=sensor;self.mesh={}
  UsdGeom.Xform.Define(stage,'/World/Cuisine').AddTranslateOp().Set(v3(origin))
  for kind,(rough,metal) in enum.items():
   path='/World/Looks/Recipe_'+kind
   m=UsdShade.Material.Define(stage,path)
   sh=UsdShade.Shader.Define(stage,path+'/PBR');sh.CreateIdAttr('UsdPreviewSurface')
   color=UsdShade.Shader.Define(stage,path+'/Color');color.CreateIdAttr('UsdPrimvarReader_float3')
   color.CreateInput('varname',Sdf.ValueTypeNames.String).Set('displayColor')
   color.CreateInput('fallback',Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(.54,.30,.121))
   sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(color.CreateOutput('result',Sdf.ValueTypeNames.Float3))
   sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
   sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
   if kind in ('reduction','pearl','fruit'):
    sh.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.43)
    sh.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).Set(.98 if kind=='reduction' else .84)
    sh.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.085 if kind!='pearl' else .115)
   m.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput('surface',Sdf.ValueTypeNames.Token))
   self.add_mesh(kind,m)
   for name,parent in separate.items():
    if kind==parent:self.add_mesh(name,m)
 def add_mesh(self,name,m):
   stage=self.s
   q=UsdGeom.Mesh.Define(stage,'/World/Cuisine/'+name)
   q.CreateDoubleSidedAttr(True);q.CreateSubdivisionSchemeAttr('none')
   q.CreateNormalsAttr();q.SetNormalsInterpolation('vertex')
   q.CreatePointsAttr();q.CreateFaceVertexIndicesAttr();q.CreateFaceVertexCountsAttr();q.CreateExtentAttr()
   q.CreateVisibilityAttr('invisible')
   colors=q.CreateDisplayColorPrimvar('vertex')
   UsdShade.MaterialBindingAPI.Apply(q.GetPrim()).Bind(m)
   self.mesh[name]=(q.GetPointsAttr(),q.GetExtentAttr(),q.GetFaceVertexIndicesAttr(),
                    q.GetFaceVertexCountsAttr(),q.GetNormalsAttr(),colors,q.GetVisibilityAttr())
 def prepare(self,scene,pool=None,early=None):
  # The CPU worker constructs independent value arrays only. USD writes
  # and the renderer are exclusively on the main thread.
  # One ordered producer computes deltas against its preceding build.
  # The main thread may still be rendering that predecessor.
  last=getattr(self,'_prepared',{})
  updates={}
  # Parallelize only pure per-mesh normal solves. The previous scene
  # and change list stay with one ordered producer.
  jobs={};changes={}
  for name in (*enum,*separate):
   if early and name in early:continue
   previous=last.get(name)
   if name not in scene or not len(scene[name][1]):
    if previous is not None and len(previous[1]):updates[name]=[(6,'invisible')]
    continue
   p,ix,c,t,i=scene[name]
   new=previous is None or not len(previous[1])
   changed=new or not unchanged(previous[0],p)
   faces=new or not unchanged(previous[1],ix)
   if (faces or changed) and pool is not None and len(ix)>25000:
    jobs[name]=pool.submit(self.sensor.normals,p,ix)
   changes[name]=new,changed,faces
  # Start all heavy normals before entering the serial Vt converters.
  for name,(new,changed,faces) in changes.items():
   p,ix,c,t,i=scene[name]
   previous=last.get(name)
   values=[]
   if changed:
    values.extend(((0,packed(p)),(1,Vt.Vec3fArray.FromNumpy(bounds(p)))))
   if faces:
    values.append((2,packed(ix)))
    if new or len(previous[1])!=len(ix):values.append((3,Vt.IntArray(len(ix),3)))
   if (faces or changed) and name not in jobs:
    values.append((4,packed(self.sensor.normals(p,ix))))
   if new or not unchanged(c,previous[2]):values.append((5,packed(c)))
   if new:values.append((6,'inherited'))
   if values:updates[name]=values
  for name,job in jobs.items():
   updates[name].append((4,packed(job.result())))
  if early:
   for name in (*enum,*separate):
    if name in early:
     attrs=early[name][1].result()
     if attrs:updates[name]=attrs
  self._prepared=scene
  return updates
 def publish(self,scene,updates=None):
  if updates is None:updates=self.prepare(scene)
  with Sdf.ChangeBlock():
   for name,values in updates.items():
    attrs=self.mesh[name]
    for index,value in values:attrs[index].Set(value)
