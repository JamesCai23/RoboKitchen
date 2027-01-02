"""Guarded Kit runtime. No autonomous timeline advance or rigid-body pose writes."""
from .signals import *
from .surfaces import Gallery
from .fast import same
from PIL import Image
import wave,sys,traceback
clock=time.monotonic

def packed_value(kind,src):
 # Construct a fresh, privately owned Vt value. Only the new allocation is
 # filled, never an attribute, published Vt value or caller's buffer.
 if src.size<1024 or not src.flags.c_contiguous or not src.dtype.isnative:
  return kind.FromNumpy(src)
 if isinstance(src.base,memoryview) and isinstance(src.base.obj,kind):
  value=src.base.obj
  dst=np.asarray(value)
  if dst.ctypes.data==src.ctypes.data and dst.shape==src.shape and dst.dtype==src.dtype:return value
 value=kind(len(src))
 dst=np.asarray(value)
 if (dst.shape!=src.shape or dst.dtype!=src.dtype or dst.flags.owndata
     or not dst.flags.c_contiguous or not isinstance(dst.base,memoryview)):
  return kind.FromNumpy(src)
 # Vt exports a const buffer even for a newly allocated array. Initialize
 # its POD storage before the first Set, checking the actual Vt payload.
 ct.memmove(dst.ctypes.data,src.ctypes.data,src.nbytes)
 if not np.array_equal(np.asarray(value),src):return kind.FromNumpy(src)
 return value

class Scene:
 def __init__(self,m,out,app):
  from . import fast
  self.app=app
  gpu=int(os.environ['GPU'])
  import omni.usd,omni.physx,carb,omni.replicator.core as rep,omni.physics.tensors as tensors
  from pxr import UsdUtils,UsdGeom,UsdPhysics,Gf,Sdf,UsdShade,Vt,PhysxSchema,PhysicsSchemaTools,UsdLux
  self.carb=carb;self.rep=rep;self.Gf=Gf;self.Vt=Vt;self.geom=UsdGeom
  ctx=omni.usd.get_context()
  if not ctx.open_stage(str(scene/'scene.usda')):raise RuntimeError('Kitchen 09')
  s=self.s=ctx.get_stage();s.SetEditTarget(s.GetSessionLayer())
  spec=json.loads((scene/'interaction.json').read_text())
  removed=[]
  for path in spec['loose']:
   # Clear loose staging props in the task aisle. Keep remote furniture fixed.
   p=s.GetPrimAtPath(path)
   if not p:continue
   if path.split('/')[-1] in ['Stockpot','CasseroleLid','Kettle','BlueSkillet','ServingSpoon','Ladle','Turner','Fork']:
    p.SetActive(False);removed.append(path)
   else:UsdPhysics.RigidBodyAPI(p).CreateKinematicEnabledAttr(True)
  ph=UsdPhysics.Scene.Define(s,'/World/physics');ph.CreateGravityMagnitudeAttr(9.81);ph.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
  pa=PhysxSchema.PhysxSceneAPI.Apply(ph.GetPrim());pa.CreateEnableGPUDynamicsAttr(False);pa.CreateBroadphaseTypeAttr('MBP');pa.CreateSolverTypeAttr('TGS')
  self.flame=s.GetPrimAtPath('/World/Ignition1').GetAttribute('visibility')
  for rec in spec['joints']:
   p=s.GetPrimAtPath(rec['joint'])
   linear=p.IsA(UsdPhysics.PrismaticJoint)
   drive=UsdPhysics.DriveAPI.Apply(p,'linear' if linear else 'angular')
   drive.CreateTargetPositionAttr(0.);drive.CreateTargetVelocityAttr(0.)
   drive.CreateMaxForceAttr(float(rec['force']));drive.CreateDampingAttr(34. if linear else 4.);drive.CreateStiffnessAttr(460. if linear else 24.)
   if rec['joint']=='/World/FrontRight/Mount':self.knob=drive
  # Elastic load transducers, force from each coupled fixture at its actual support.
  self.cells=[];self.points=[]
  for i,xyz0 in enumerate([*m.b[:5,:3],[.267,-.318,.946]]):
   path='/World/Cell%d'%i
   point=Gf.Vec3f(*map(float,xyz0));self.points.append(carb.Float3(*map(float,xyz0)))
   prim=UsdGeom.Xform.Define(s,path)
   prim.AddTranslateOp().Set(Gf.Vec3d(*map(float,xyz0)))
   rb=prim.GetPrim();UsdPhysics.RigidBodyAPI.Apply(rb)
   PhysxSchema.PhysxRigidBodyAPI.Apply(rb).CreateDisableGravityAttr(True)
   ma=UsdPhysics.MassAPI.Apply(rb);ma.CreateMassAttr(.215);ma.CreateDiagonalInertiaAttr(Gf.Vec3f(.001))
   ma.CreateCenterOfMassAttr(Gf.Vec3f(0))
   axis=UsdPhysics.PrismaticJoint.Define(s,path+'/Support')
   axis.CreateBody1Rel().SetTargets([Sdf.Path(path)]);axis.CreateAxisAttr('Z')
   axis.CreateLocalPos0Attr(point);axis.CreateLocalPos1Attr(Gf.Vec3f(0))
   axis.CreateLowerLimitAttr(-.004);axis.CreateUpperLimitAttr(.001)
   drv=UsdPhysics.DriveAPI.Apply(axis.GetPrim(),'linear')
   drv.CreateTargetPositionAttr(0.);drv.CreateStiffnessAttr(45000.);drv.CreateDampingAttr(196.);drv.CreateMaxForceAttr(125.)
   self.cells.append(PhysicsSchemaTools.sdfPathToInt(path))
  self.track=Gallery(m);self.thermal=Thermal(m)
  self.nodes={};self.wet={};self.cid=None;self.burning=None
  # Narrow overhead work lights seen in the wet surface at oblique incidence.
  for j,pt in enumerate([(.39,.208,1.455),(.43,-.089,1.455)]):
   light=UsdLux.RectLight.Define(s,'/World/ChowderLight%d'%j)
   light.CreateWidthAttr(.395);light.CreateHeightAttr(.051)
   light.CreateIntensityAttr(3400.);light.AddTranslateOp().Set(Gf.Vec3d(*pt))
  for k,rough,metal in [('metal',.24,.83),('wood',.42,0.),('tissue',.294,0.),('glaze',.19,.02),('liquid',.105,0.),('crumb',.73,0.),('powder',.84,0.)]:
   path='/World/Chowder/'+k
   mat=UsdShade.Material.Define(s,path+'Finish')
   surf=UsdShade.Shader.Define(s,path+'Finish/surface');surf.CreateIdAttr('UsdPreviewSurface')
   var=UsdShade.Shader.Define(s,path+'Finish/read');var.CreateIdAttr('UsdPrimvarReader_float3')
   var.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
   var.CreateOutput('result',Sdf.ValueTypeNames.Float3)
   surf.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(var.ConnectableAPI(),'result')
   surf.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough);surf.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
   if k=='liquid':
    surf.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.35)
    surf.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).Set(.74)
    surf.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.075)
   if k=='tissue':
    wet=UsdShade.Shader.Define(s,path+'Finish/wet');wet.CreateIdAttr('UsdPrimvarReader_float')
    wet.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('coat')
    wet.CreateOutput('result',Sdf.ValueTypeNames.Float)
    surf.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).ConnectToSource(wet.ConnectableAPI(),'result')
    surf.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.145)
   surf.CreateOutput('surface',Sdf.ValueTypeNames.Token);mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(),'surface')
   for name in (fast.tissues if k=='tissue' else fast.liquids if k=='liquid' else (k,)):
    node=UsdGeom.Mesh.Define(s,'/World/Chowder/'+name);node.CreateSubdivisionSchemeAttr('none');node.CreateDoubleSidedAttr(True)
    if k=='tissue':
     self.wet[name]=UsdGeom.PrimvarsAPI(node.GetPrim()).CreatePrimvar('coat',Sdf.ValueTypeNames.FloatArray,'vertex')
    if k in ('liquid','tissue'):
     node.CreateNormalsAttr();node.SetNormalsInterpolation('vertex')
    node.CreateDisplayColorPrimvar('vertex');node.CreatePointsAttr();node.CreateFaceVertexIndicesAttr();node.CreateFaceVertexCountsAttr()
    node.CreateExtentAttr();node.CreateVisibilityAttr()
    UsdShade.MaterialBindingAPI.Apply(node.GetPrim()).Bind(mat);self.nodes[name]=node
  cam=self.cam=UsdGeom.Camera.Define(s,'/World/ChowderCamera')
  self.op=cam.AddTransformOp()
  cam.CreateHorizontalApertureAttr(36.);cam.CreateVerticalApertureAttr(20.25)
  cam.CreateClippingRangeAttr(Gf.Vec2f(.008,60.))
  cfg=carb.settings.get_settings()
  for k,v in [('post/aa/op',3),('post/dlss/execMode',2),('indirectDiffuse/enabled',True),('ambientOcclusion/enabled',True)]:
   cfg.set('/rtx/'+k,v)
  self.Sdf=Sdf
  self.last={};self.shown={}
  self.fields=fast.Geometry(self.track,m)
  self.fields.vt=Vt
  self.fields.packetize=self.packetize
  self.planned={}
  self.attrs={k:(n.GetPointsAttr(),n.GetDisplayColorPrimvar(),n.GetExtentAttr(),n.GetNormalsAttr(),n.GetFaceVertexIndicesAttr(),n.GetFaceVertexCountsAttr(),n.GetVisibilityAttr()) for k,n in self.nodes.items()}
  start=self.fields.prepare(m).result()
  self.publish(m,'prep',start)
  for _ in range(5):self.app.update()
  self.sim=omni.physx.get_physx_simulation_interface()
  self.eng=omni.physx.get_physx_interface()
  self.sid=UsdUtils.StageCache.Get().Insert(s).ToLongInt()
  self.sim.attach_stage(self.sid);self.t=0
  self.sim.simulate(1e-6,self.t);self.sim.fetch_results();self.t+=1e-6
  self.tensor=tensors.create_simulation_view('numpy',self.sid)
  self.all=self.tensor.create_rigid_body_view('/World/*')
  initial=self.all.get_transforms().copy()
  self.all.get_velocities()
  self.view=self.tensor.create_rigid_body_view('/World/Cell*')
  self.neutral=self.view.get_transforms().copy()
  self.dial=self.tensor.create_rigid_body_view('/World/FrontRight')
  self.dial.get_transforms()
  if len(self.neutral)!=6:raise RuntimeError(('scale count',len(self.neutral)))
  self.order=[int(np.argmin(np.linalg.norm(self.neutral[:,:3]-point,axis=1))) for point in [*m.b[:5,:3],[.267,-.318,.946]]]
  assert len(set(self.order))==6
  self.cell=np.zeros(6);self.target=-1
  self.physics_step=getattr(self.tensor,'step',None)
  self.applied=np.zeros((6,3),np.float32)
  self.torques=np.zeros_like(self.applied)
  self.cell_indices=np.arange(6,dtype=np.int32)
  self.application=np.empty((6,3),np.float32)
  self.application[self.order]=np.asarray([*m.b[:5,:3],[.267,-.318,.946]],np.float32)
  assert np.array_equal(self.application[:,:2],self.neutral[:,:2]) or np.max(abs(self.application[:,:2]-self.neutral[:,:2]))<1e-5
  self.tensor_n=self.scene_n=0
  print('SIX_CELLS',self.order,self.view.prim_paths,'tensor',bool(self.physics_step),flush=True)
  # Calibrate the effective implicit joint response once, with a known
  # external calibration force independent of the recipe or support state.
  self.gain=np.full(6,45000.)
  for _ in range(6):self.transduce(np.full(6,19.62))
  cal=self.travel.copy()
  if not np.all((cal>.0001)&(cal<.001)):raise RuntimeError(('calibration',cal))
  self.gain=19.62/cal
  for _ in range(6):self.transduce(np.zeros(6))
  dump(out/'calibration.json',dict(applied_N=19.62,nominal_N_m=45000,travel_m=cal,measured_N_m=self.gain,unloaded_m=self.travel))
  for _ in range(8):self.dynamics(m)
  import carb.settings,omni.hydratexture as ht,omni.kit.app
  from carb.eventdispatcher import get_eventdispatcher
  settings=carb.settings.get_settings()
  settings.set('/omni/replicator/disableAnnotatorGate',True)
  settings.set('/omni/replicator/RTSubframes',1)
  settings.set('/rtx/ecoMode/enabled',False)
  settings.set('/rtx-transient/dlssg/enabled',False)
  settings.set('/rtx/post/motionblur/enabled',False)
  self.kit=omni.kit.app.get_app()
  self.rp=rep.create.render_product('/World/ChowderCamera',(1152,648),render_vars=['LdrColor'])
  texture=self.rp.hydra_texture
  def arrived(event):
      info=texture.get_frame_info(event['result_handle'])
      self.receipt=dict(frame=int(info['frame_number']),resolution=list(map(int,info['resolution'])),
                        view=np.asarray(info['view']).tolist(),projection=np.asarray(info['projection']).tolist())
  self.subscription=get_eventdispatcher().observe_event(observer_name='09C4 native exposures',
      event_name=ht.GLOBAL_EVENT_DRAWABLE_CHANGED,on_event=arrived,filter=texture.get_event_key())
  self.host=None;self.receipt=None;self.frame=-1
  self.sensors=[]
  for name in ('rgb','distance_to_image_plane'):
      sensor=rep.AnnotatorRegistry.get_annotator(name)
      sensor.attach(self.rp)
      self.sensors.append(sensor)
  self.eng.update_transformations(False,True,True)
  # Keep the capture graph running on a *paused* timeline. Direct
  # PhysX support substeps remain the sole owner of simulation time.
  import asyncio,omni.timeline
  texture.set_updates_enabled(True)
  rep.orchestrator.set_capture_on_play(False)
  for _ in range(4):
      rep.orchestrator.step(rt_subframes=1,delta_time=0.,pause_timeline=True,wait_for_render=True)
  self.timeline=omni.timeline.get_timeline_interface()
  rep.orchestrator.set_capture_on_play(False)
  self.timeline.pause()
  self.timeline.set_auto_update(False)
  self.timeline.commit_silently()
  self.paused_at=self.timeline.get_current_time()
  future=asyncio.ensure_future(rep.orchestrator.run_async(start_timeline=False))
  for _ in range(120):
      if future.done():break
      self.kit.update()
  if not future.done():raise RuntimeError('Native graph startup failure')
  future.result()
  self.render(32)
  dump(out/'runtime.json',dict(kitchen=str(scene),removed=removed,global_bodies=len(initial),cell_order=self.order,cell_tare_xyz_q=self.neutral,python=sys.version,device=gpu,numpy=np.__version__,seed=904,engine='Isaac Sim',cell_N=self.cell,initial_support=m.b[:5,25]))
  import cv2
  cv2.setNumThreads(1)
  rgb,depth=self.raw()
  ids,ck,stats=self.thermal.pair(start[1],self.calib,depth)
  if stats['valid']<200 or rgb.std()<1:raise RuntimeError('missing initial kitchen exposure')
  np.savez(out/'prime.npz',rgb=rgb,depth_m=depth[2::4,2::4],part_id=ids,cK=ck,camera=self.calib)
  print('READY',self.cell,stats['valid'],flush=True)
 def render(self,k=1):
  before=[int(a.get_node().get_compute_count())for a in self.sensors]
  for _ in range(k):self.kit.update()
  after=[int(a.get_node().get_compute_count())for a in self.sensors]
  if not all(a>b for a,b in zip(after,before)):raise RuntimeError(('missing native exposure',before,after))
  self.counters=(before,after)
  if self.timeline.is_playing() or self.timeline.get_current_time()!=self.paused_at:
      raise RuntimeError('Rendering advanced the paused timeline')
 def raw(self):
  import warp as wp,cv2
  if self.receipt is None or self.receipt['frame']<=self.frame:raise RuntimeError('Stale RTX exposure')
  self.frame=self.receipt['frame']
  planes=tuple(a.get_data(device='cuda:0',do_array_copy=False) for a in self.sensors)
  if self.host is None:
   assert all(a.device.is_cuda and a.device.ordinal==0 for a in planes)
   self.copy_stream=wp.get_stream(planes[0].device)
   self.host=tuple(wp.empty_like(a,device='cpu',pinned=True) for a in planes)
  for dst,src in zip(self.host,planes):wp.copy(dst,src,stream=self.copy_stream)
  wp.synchronize_stream(self.copy_stream)
  rgba,z=(a.numpy() for a in self.host)
  rgb=cv2.cvtColor(rgba,cv2.COLOR_RGBA2RGB) if rgba.shape[-1]==4 else rgba.copy()
  assert rgb.shape==(648,1152,3) and rgb.dtype==np.uint8 and z.size==648*1152
  return rgb,z.reshape(648,1152).copy()
 def dynamics(self,m):
  b=m.b
  target=0. if m.burn==0 else min(104.,14+m.gas*.043)
  if abs(target-self.target)>.4:
   self.knob.GetTargetPositionAttr().Set(float(target));self.target=target
  loads=np.r_[b[:5,25],0.]
  if b[0,1]<-.18:loads[5],loads[0]=loads[0],0.
  self.transduce(loads)
  self.valve=self.dial.get_transforms().copy()
 def transduce(self,loads):
  # One physical world, six elastic supports. Keep the original force
  # points, cell ordering, TGS clock and all 12 independent force submissions.
  if self.physics_step is None:
   forces=[self.carb.Float3(0.,0.,-float(min(110,x))) for x in loads]
  else:self.applied[self.order,2]=-np.minimum(loads,110.)
  for j in range(12):
   if self.physics_step is None:
    for i,uid in enumerate(self.cells):
     self.sim.apply_force_at_pos(self.sid,uid,forces[i],self.points[i],'Force')
   else:
    self.view.apply_forces_and_torques_at_position(self.applied,self.torques,self.application,self.cell_indices,True)
   if self.physics_step is not None and j<11:
    if self.physics_step(1/240) is False:raise RuntimeError('native tensor step failed')
    self.tensor_n+=1
   else:
    self.sim.simulate(1/240,self.t);self.sim.fetch_results()
    self.scene_n+=1
   self.t+=1/240
  if (self.tensor_n+self.scene_n)%12:raise RuntimeError('incomplete support interval')
  self.travel=(self.neutral[:,2]-self.view.get_transforms()[:,2])[self.order].astype('d')
  self.cell=self.travel*self.gain
 def packetize(self,data,faces,coat):
  # CPU producer constructs owned Vt arrays. It has no access to prims,
  # stage or sensors. Only the Kit thread can commit a packet, in order.
  Vt=self.Vt;prepared={}
  for k,(v,idx) in data.items():
   if not len(idx):continue
   pt,col,box,nrm=faces[k]
   old=self.planned.get(k,(None,)*6)
   wet=coat.get(k)
   vals=(pt,col,nrm,wet,idx,box)
   fields=[]
   for j,src in enumerate(vals):
    if src is None or src is old[j] or same(src,old[j]):continue
    if j==4:
     fields.append((4,packed_value(Vt.IntArray,src.ravel())))
     if old[4] is None or len(old[4])!=len(idx):fields.append((5,Vt.IntArray(len(idx),3)))
    else:
     fields.append(((0,1,3,7,4,2)[j],packed_value(Vt.FloatArray if j==3 else Vt.Vec3fArray,src)))
   self.planned[k]=vals
   prepared[k]=fields
  return prepared
 def publish(self,m,key,ready):
  Gf=self.Gf;Vt=self.Vt
  if self.burning!=(m.gas>0):
   self.burning=m.gas>0
   self.flame.Set('inherited' if self.burning else 'invisible')
  if self.cid!=key:
   self.cid=key
   p=camera(key,m.b[m.receiver,:3] if key=='service_pose' else None);e,x,y,f=p[:3],p[3:6],p[6:9],p[9:12]
   mat=Gf.Matrix4d(*map(float,[*x,0,*y,0,*-f,0,*e,1]))
   self.op.Set(mat);self.cam.CreateFocalLengthAttr(float(p[12]/32))
   # read back the authored native pinhole, not viewport settings
   T=np.array(self.cam.ComputeLocalToWorldTransform(0.))
   self.calib=np.r_[T[3,:3],T[0,:3],T[1,:3],-T[2,:3],1152*self.cam.GetFocalLengthAttr().Get()/self.cam.GetHorizontalApertureAttr().Get()]
  _,data,faces,coat,_,_=ready
  with self.Sdf.ChangeBlock():
   for k,(v,idx) in data.items():
    points,colour,extent,normals,indices,counts,visible=self.attrs[k]
    show=bool(len(idx))
    if self.shown.get(k)!=show:
     visible.Set('inherited' if show else 'invisible');self.shown[k]=show
    if not show:continue
    for channel,payload in ready[0].pending_attrs[k]:
     attr=self.wet[k] if channel==7 else self.attrs[k][channel]
     if not attr.Set(payload):raise RuntimeError(('mesh publication failed',k,channel))
  return data

 def prime(self):
  pass
