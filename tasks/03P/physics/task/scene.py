"""Live kitchen fixtures, display surfaces and PhysX contacts for 03P."""
from pathlib import Path
import numpy as np
from .mechanics import *
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf,Vt,Sdf
DATA=Path('../references/runtime').resolve()
def vt(a):return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a,dtype=np.float32))
def unit(a):return a/np.maximum(1.e-12,np.linalg.norm(a,axis=-1,keepdims=True))
def material(stage,name,color,rough=.25,metal=0.,opacity=1.,ior=1.43):
 m=UsdShade.Material.Define(stage,'/Wash/Finishes/'+name)
 p=UsdShade.Shader.Define(stage,m.GetPath().AppendChild('Surface'))
 p.CreateIdAttr('UsdPreviewSurface')
 p.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
 for key,x in [('roughness',rough),('metallic',metal),('opacity',opacity),('ior',ior)]:
  p.CreateInput(key,Sdf.ValueTypeNames.Float).Set(x)
 m.CreateSurfaceOutput().ConnectToSource(p.ConnectableAPI(),'surface')
 return m
def bind(p,m):
 if m:UsdShade.MaterialBindingAPI.Apply(p.GetPrim()).Bind(m)
def update(m,v,normals=None):
 a=np.asarray(v,dtype=np.float32).reshape(-1,3)
 m.GetPointsAttr().Set(vt(a));m.GetExtentAttr().Set(vt(np.vstack((a.min(0),a.max(0)))))
 if normals is not None:m.GetNormalsAttr().Set(vt(normals.reshape(-1,3)))
def mesh(s,path,v,faces,shader=None,colors=None,normals=None):
 m=UsdGeom.Mesh.Define(s,path)
 m.CreateDoubleSidedAttr(True);m.CreateSubdivisionSchemeAttr('none')
 if isinstance(faces,np.ndarray):
  counts=np.full(len(faces),faces.shape[1],np.int32);idx=np.ascontiguousarray(faces.ravel(),np.int32)
 else:
  counts=np.array([len(f)for f in faces],np.int32);idx=np.array([x for f in faces for x in f],np.int32)
 m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(counts));m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(idx))
 if normals is not None:m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
 if colors is not None:
  c=m.GetDisplayColorPrimvar();c.SetInterpolation(UsdGeom.Tokens.vertex);c.Set(vt(colors.reshape(-1,3)))
 update(m,v,normals);bind(m,shader)
 return m
def grid(rows,cols,wrap=True):
 a=np.arange(rows*cols).reshape(rows,cols)[:-1]
 b=np.roll(a,-1,axis=1)
 if not wrap:a,b=a[:,:-1],b[:,:-1]
 return np.stack((a,b,b+cols,a+cols),axis=-1).reshape(-1,4)
def revolve(s,path,m,p,profile,n=80):
 a=2*pi*np.arange(n)/n
 v=np.array([np.stack([r*np.cos(a),r*np.sin(a),np.full(n,h)],axis=1)for r,h in profile])
 v+=np.array(p)[None,None,:]
 return mesh(s,path,v,grid(len(profile),n),m)
def cube(s,path,p,size,shader=None,collider=False,hidden=False):
 q=UsdGeom.Cube.Define(s,path)
 q.CreateSizeAttr(1.);q.AddTranslateOp().Set(Gf.Vec3d(*p));q.AddScaleOp().Set(Gf.Vec3f(*size))
 if hidden:q.CreateVisibilityAttr('invisible')
 bind(q,shader)
 if collider:UsdPhysics.CollisionAPI.Apply(q.GetPrim())
 return q
def cylinder(s,path,p,r,height,shader=None,collider=False,hidden=False):
 q=UsdGeom.Cylinder.Define(s,path)
 q.CreateRadiusAttr(r);q.CreateHeightAttr(height);q.CreateAxisAttr('Z')
 q.AddTranslateOp().Set(Gf.Vec3d(*p));bind(q,shader)
 if hidden:q.CreateVisibilityAttr('invisible')
 if collider:UsdPhysics.CollisionAPI.Apply(q.GetPrim())
 return q
def rounded(s,path,p,m,n,profile):
 a=np.linspace(.0,.5*pi,n,endpoint=True)
 x=np.r_[np.cos(a),-np.sin(a),-np.cos(a),np.sin(a)]
 y=np.r_[np.sin(a),np.cos(a),-np.sin(a),-np.cos(a)]
 sx=np.repeat([1,-1,-1,1],n);sy=np.repeat([1,1,-1,-1],n)
 pts=np.array([np.stack([(hx-r)*sx+r*x,(hy-r)*sy+r*y,np.full(len(x),z)],axis=1)for hx,hy,r,z in profile])
 return mesh(s,path,np.asarray(p)+pts,grid(len(profile),len(x)),m)
def make_finish(s):
 return dict(teal=material(s,'Lagoon',(.018,.22,.176),.248),steel=material(s,'BrushedNickel',(.52,.57,.59),.237,.88),
  white=material(s,'Porcelain',(.871,.86,.764),.245),clutch=material(s,'Sleeve',(.035,.042,.038),.5),
  glass=material(s,'Copolyester',(.85,.93,.947),.075,.0,.22,1.095),
  trimA=material(s,'SeaGlass',(.023,.294,.32),.295),trimB=material(s,'Persimmon',(.595,.145,.023),.32),
  strap=material(s,'Bronze',(.48,.235,.065),.27,.6),wood=material(s,'Endgrain',(.312,.127,.049),.41),
  water=material(s,'Water',(.726,.921,.96),.042,0.,.123,1.333),
  drop=material(s,'Bead',(.861,.969,.986),.038,0.,.113,1.333),grit=material(s,'Sand',(.064,.033,.008),.69),
  pool=material(s,'Collector',(.32,.609,.69),.043,.0,.21,1.333))
def setup(s,physx=None):
 UsdGeom.Xform.Define(s,'/Wash')
 m=make_finish(s)
 if not any(x.IsA(UsdPhysics.Scene)for x in s.Traverse()):
  scene=UsdPhysics.Scene.Define(s,'/Wash/Gravity')
  scene.CreateGravityDirectionAttr((0,0,-1));scene.CreateGravityMagnitudeAttr(G)
  if physx:
   physics=physx.PhysxSceneAPI.Apply(scene.GetPrim())
   physics.CreateEnableGPUDynamicsAttr(False);physics.CreateBroadphaseTypeAttr('MBP')
 for node in s.Traverse():
  if node.IsA(UsdPhysics.Scene):
   cfg=physx.PhysxSceneAPI.Apply(node)
   cfg.CreateEnableGPUDynamicsAttr(False);cfg.CreateBroadphaseTypeAttr('MBP')
   cfg.CreateSolverTypeAttr('TGS');cfg.CreateTimeStepsPerSecondAttr(round(1./DT))
 # Two open boxes with rolled coloured lips and contoured bases.
 for i,center in enumerate(BOX):
  k='/Wash/Box'+str(i);tone=m['trimA'if i==0 else'trimB']
  rounded(s,k+'/Sides',center,m['glass'],14,[(.119,.091,.017,.003),(.121,.092,.017,.004),(.124,.095,.018,.054),(.124,.095,.018,.058),(.121,.092,.016,.058),(.118,.089,.015,.006),(.119,.091,.017,.003)])
  rounded(s,k+'/Lip',center,tone,14,[(.123,.094,.018,.054),(.126,.097,.020,.055),(.127,.098,.021,.058),(.126,.097,.019,.060),(.122,.093,.016,.060),(.121,.092,.015,.058)])
  rounded(s,k+'/Base',center,m['white'],14,[(.0002,.0002,.00019,.0),(.115,.088,.013,.0),(.120,.092,.017,.003),(.117,.088,.014,.006),(.0002,.0002,.00019,.006)])
  cube(s,k+'/Bed',center+[0.,0.,.003],[.226,.169,.006],None,True,True)
  for j,(ax,side)in enumerate(((0,-1),(0,1),(1,-1),(1,1))):
   p=center.copy();p[ax]+=side*(.121 if ax==0 else .091);p[2]+=.028
   cube(s,k+'/Wall'+str(j),p,[.004,.158,.053]if ax==0 else [.216,.004,.053],None,True,True)
 # Two bridge rails support the outer collector above the rear sink and
 # leave its eccentric outlet clear. Separate rails carry the lid.
 for n,y in enumerate([-1.535,-1.321]):
  cube(s,'/Wash/Bridge'+str(n),[.865,y,.922],[.634,.059,.024],m['wood'],True)
  cube(s,'/Wash/Edge'+str(n),[.865,y,.930],[.642,.060,.0021],m['steel'])
 cube(s,'/Wash/RinseSeat',[.869,-1.04,.919],[.642,.048,.018],m['steel'],True)
 for j,y in enumerate([-1.116,-.964]):cube(s,'/Wash/Pier'+str(j),[.869,y,.917],[.642,.009,.014],m['steel'],True)
 part={}
 for k,path,p in [('rotor',PATH['rotor'],RINSE),('lid',PATH['lid'],LID),('receiver',PATH['receiver'],BOWL)]:
  prefix,name=path.rsplit('/',1)
  prim=UsdGeom.Xform.Define(s,prefix).GetPrim()
  prim.GetReferences().AddReference(str(DATA/('assets/en_03p_'+name+'/model.usdc')))
  body=part[k]=s.GetPrimAtPath(path)
  assert body.IsValid()
  body.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*p)+Gf.Vec3d(0.,0.,.00006 if k!='receiver'else 0.))
  if k=='receiver':
   UsdPhysics.RigidBodyAPI(body).CreateRigidBodyEnabledAttr(False)
   continue
  api=UsdPhysics.MassAPI.Apply(body);api.CreateMassAttr(M[k])
  api.CreateCenterOfMassAttr((0.,0.,COM[k]))
  api.CreateDiagonalInertiaAttr((.0015,.0015,.00195)if k=='rotor'else (.00101,.00101,.00154))
  api.CreatePrincipalAxesAttr(Gf.Quatf(1.))
  # A sliding upright guide with a free spindle. In the joint frame
  # twist (X) is world Z. The two constrained swings cannot apply yaw
  # torque. All translation, including the pin approach, stays free.
  guide=UsdPhysics.Joint.Define(s,'/Wash/Guide_'+k)
  guide.CreateBody1Rel().SetTargets([body.GetPath()])
  guide.CreateLocalPos0Attr(Gf.Vec3f(*p))
  basis=Gf.Quatf(2**-.5,0.,-2**-.5,0.)
  guide.CreateLocalRot0Attr(basis)
  guide.CreateLocalRot1Attr(basis)
  for swing in ('rotY','rotZ'):
   lim=UsdPhysics.LimitAPI.Apply(guide.GetPrim(),swing)
   lim.CreateLowAttr(1.)
   lim.CreateHighAttr(-1.)
  if physx:
   b=physx.PhysxRigidBodyAPI.Apply(body)
   b.CreateAngularDampingAttr(.065)
   b.CreateSolverPositionIterationCountAttr(16)
   b.CreateSolverVelocityIterationCountAttr(4)
   if hasattr(b,'CreateMaxAngularVelocityAttr'):b.CreateMaxAngularVelocityAttr(2300.)
   physx.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.)
 for name in [PATH['receiver']+'/base',PATH['rotor']+'/disk']:
  UsdGeom.Imageable(s.GetPrimAtPath(name)).MakeInvisible()
 # Working circular outlet, fitted bearing and a spring-return drain button.
 root=PATH['receiver'];th=np.arange(144)*2*pi/144
 dx=.102
 rays=-dx*np.cos(th)+np.sqrt(.126**2-dx**2*np.sin(th)**2)
 pts=np.array([np.stack((dx+rad*np.cos(th),rad*np.sin(th),np.full(144,z)),1)for rad,z in
   ((.0135,.006),(.0135,.0),(rays,.0),(rays,.006),(.0135,.006))])
 mesh(s,root+'/Tray',pts,grid(5,144),m['white'])
 revolve(s,root+'/Grommet',m['steel'],[dx,0.,0.],[(.0136,.0062),(.0135,-.015),(.017,-.015),(.017,.006),(.016,.0064),(.0136,.0062)])
 cylinder(s,root+'/Pivot',[0.,0.,.009],.021,.006,m['steel'],True)
 revolve(s,root+'/PivotLip',m['teal'],[0.,0.,0.],[(.020,.006),(.022,.008),(.021,.011),(.019,.011)])
 # Match the bundled 118 mm rolled lip. Its stock 116 mm wall
 # collision proxies let the lid pass 2 mm below the visible rim.
 # Twenty-four separate pads leave the opening clear for the basket.
 for i in range(24):
  angle=i*pi/12
  pad=cube(s,root+'/LipSeat'+str(i),[.124*cos(angle),.124*sin(angle),.117],[.004,.030,.002],None,True,True)
  UsdGeom.Xformable(pad).AddRotateZOp().Set(float(i*15))
  pad.GetPrim().GetAttribute('xformOpOrder').Set(['xformOp:translate','xformOp:rotateZ','xformOp:scale'])
 # Retain the supplied slotted cage walls. The original disk retains
 # its support collider underneath the detailed slotted food surface.
 root=PATH['rotor']
 revolve(s,root+'/Foot',m['teal'],[0.,0.,0.],[(.0001,.008),(.024,.008),(.026,.013),(.024,.016),(.0001,.016)])
 for j,r in enumerate((.042,.064,.086,.104)):
  revolve(s,root+'/Band'+str(j),m['teal'],[0.,0.,0.],[(r-.002,.013),(r+.002,.013),(r+.002,.0158),(r-.002,.016),(r-.002,.013)])
 for j in range(48):
  angle=j*2*pi/48
  q=cube(s,root+'/Radial'+str(j),[.064*cos(angle),.064*sin(angle),.0144],[.083,.00235,.003],m['teal'])
  q.GetPrim().GetAttribute('xformOpOrder').Set(['xformOp:translate','xformOp:scale'])
  x=UsdGeom.Xformable(q);x.AddRotateZOp().Set(float(j*7.5))
  q.GetPrim().GetAttribute('xformOpOrder').Set(['xformOp:translate','xformOp:rotateZ','xformOp:scale'])
 for j,z in enumerate((.043,.077)):
  revolve(s,root+'/Rail'+str(j),m['teal'],[0.,0.,0.],[(.104,z-.0015),(.108,z-.0015),(.108,z+.0015),(.104,z+.0015),(.104,z-.0015)])
 cube(s,root+'/Index',[.107,0.,.086],[.004,.008,.018],m['trimB'])
 # Expose the supplied 32-spoke lid. A small rotor-index inlay
 # on the slotted basket, inside the clutch, follows native rotation.
 cube(s,root+'/IndexTop',[.099,.0,.1025],[.010,.017,.002],m['trimB'])
 root=PATH['lid']
 revolve(s,root+'/DriveLip',m['clutch'],[0.,0.,0.],[(.102,.0006),(.108,.0006),(.109,.0034),(.102,.0034),(.102,.0006)])
 # The existing roll1 has a flat 102–108 mm land, 106 mm above the foot.
 # Only its annulus is solid. The convex sectors rotate with the cage.
 # Eight protruding rubber ball ends on the cover load the land. The
 # 1.35 mm stand-off lets the spoked flywheel turn clear of the outer bowl.
 for i in range(32):
  th=i*pi/16
  pad=cube(s,PATH['rotor']+'/Race'+str(i),[RACE_R*cos(th),RACE_R*sin(th),.105],
           [.006,.02070,.002],None,True,True)
  UsdGeom.Xformable(pad).AddRotateZOp().Set(float(i*11.25))
  pad.GetPrim().GetAttribute('xformOpOrder').Set(['xformOp:translate','xformOp:rotateZ','xformOp:scale'])
 for i in range(8):
  th=i*pi/4
  pin=UsdGeom.Sphere.Define(s,root+'/DrivePin'+str(i))
  pin.CreateRadiusAttr(.00215)
  pin.AddTranslateOp().Set(Gf.Vec3d(RACE_R*cos(th),RACE_R*sin(th),.00215-PROJECTION))
  bind(pin,m['clutch'])
  UsdPhysics.CollisionAPI.Apply(pin.GetPrim())
 # Flush witness on the driven spoke, distinct from the orange basket mark.
 cube(s,root+'/SpokeStripe',[.081,0.,.00748],[.059,.0022,.00016],m['strap'])
 cylinder(s,root+'/IndexDot',[.016,0.,.04620],.0045,.0013,m['trimB'])
 revolve(s,root+'/KnobCollar',m['steel'],[0.,0.,0.],[(.018,.025),(.025,.026),(.025,.030),(.018,.030)])
 # Stable, thin prediction envelopes preserve the 6 mm bearing clearance.
 if physx:
  slip=UsdShade.Material.Define(s,'/Wash/Finishes/Bearing')
  ph=UsdPhysics.MaterialAPI.Apply(slip.GetPrim())
  ph.CreateStaticFrictionAttr(.065);ph.CreateDynamicFrictionAttr(.045);ph.CreateRestitutionAttr(0.)
  tread=UsdShade.Material.Define(s,'/Wash/Finishes/DriveRubber')
  rubber=UsdPhysics.MaterialAPI.Apply(tread.GetPrim())
  rubber.CreateStaticFrictionAttr(MU_S);rubber.CreateDynamicFrictionAttr(MU_D);rubber.CreateRestitutionAttr(0.)
  for prim in Usd.PrimRange(s.GetPrimAtPath('/Wash')):
   if prim.HasAPI(UsdPhysics.CollisionAPI):
    grip=prim.GetName().startswith(('DrivePin','Race'))
    # A rim and seat together predict only 0.50 mm, well short
    # of the 1.35 mm running clearance. Keep both solid.
    rim=prim.GetName().startswith(('Rim','LipSeat'))
    a=physx.PhysxCollisionAPI.Apply(prim)
    a.CreateContactOffsetAttr(.00025 if rim else (.00032 if grip else .0006))
    a.CreateRestOffsetAttr(0.)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(tread if grip else slip,UsdShade.Tokens.weakerThanDescendants,'physics')
 return m

def supports(s):
 """Static top faces in this kitchen. Keep the openings between quartz slabs."""
 cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','guide'],False,True)
 paths=['/Wash/Box%d/Bed'%i for i in range(2)]
 paths += ['/Wash/Bridge0','/Wash/Bridge1','/Wash/RinseSeat','/Wash/Pier0','/Wash/Pier1']
 paths += ['/World/Lab/top0_%d_col'%i for i in range(4)]
 paths += ['/World/Well0_%d/bottom'%i for i in range(2)]
 for i in range(2):
  paths.extend('/World/Well0_%d/'%i+k for k in ('side0','side1','end0','end1'))
 planes=[]
 for path in paths:
  p=s.GetPrimAtPath(path)
  assert p.HasAPI(UsdPhysics.CollisionAPI),path
  bounds=cache.ComputeWorldBound(p).ComputeAlignedRange()
  lo,hi=bounds.GetMin(),bounds.GetMax()
  planes.append((path,lo[0],hi[0],lo[1],hi[1],hi[2]))
 return sorted(planes,key=lambda x:-x[-1])
