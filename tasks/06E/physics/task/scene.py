"""06E composition on the assigned Orchard island. SI, world Z up."""
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom as G,UsdShade as S,UsdPhysics as P,Gf,Sdf,Vt

ORIGIN=np.array([-1.103,-1.594,.9522])
def world(x,y,z):return ORIGIN+[x,y,z]
def approach_sign(lot):
 # After serving the front row, its vacant area gives the rear row
 # an unobstructed approach, clear of the outer curb.
 return 1
FOOD=[world(x,y,.0143) for y in (.120,-.118) for x in (-.105,0,.105)]
PLATES=[world(-.281,-.050,.009),world(.281,-.050,.009)]
REST=world(-.272,.186,0)
# Block top at z = 0.952 m. Keep the parked cloth clear of the neck's
# entire path, including pickup and return. Wrist preload is 0.11 N.
BLOCK_Z=.952
WASH=world(.349,.168,0.)
WASH[2]=BLOCK_Z+.00130-.00025
PAD_HALF=np.array([.0485,.050,.008])
PAD=world(.245,.217,.0083)
START=world(-.105,.253,.0024)
BLADE='/Kitchen/Turner/SlottedBlade'
CLOTH='/Kitchen/Cloth/LinenPad'
COMAL='/Kitchen/Griddle/Comal'
SEAT='/Kitchen/Rest/StoneRest'
DISH=['/Kitchen/PlateA','/Kitchen/PlateB']
SEG=['Tortilla0','Tortilla0Toe','Tortilla0Heel']
FOODS=[[f'/Kitchen/Maize{i}/{s}' for s in SEG] for i in range(6)]
CRUMBS=[f'/Kitchen/Crumb{i}' for i in range(7)]
CRUMBX=.050
CRUMBY=-.144
H=.0125
SUB=4
def material(s,path,color,rough,metal=0):
 m=S.Material.Define(s,path);sh=S.Shader.Define(s,path+'/Surface');sh.CreateIdAttr('UsdPreviewSurface')
 for k,t,v in [('diffuseColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*color)),('roughness',Sdf.ValueTypeNames.Float,rough),('metallic',Sdf.ValueTypeNames.Float,metal)]:sh.CreateInput(k,t).Set(v)
 m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface');return m
def bind(p,m):S.MaterialBindingAPI.Apply(p).Bind(m)
def lathe(s,path,profile,n):
 a=np.arange(n)*2*np.pi/n
 points=[(r*np.cos(t),r*np.sin(t),z) for r,z in profile for t in a]
 faces=[[j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i] for j in range(len(profile)-1) for i in range(n)]
 m=G.Mesh.Define(s,path);m.CreatePointsAttr(points);m.CreateFaceVertexCountsAttr([4]*len(faces));m.CreateFaceVertexIndicesAttr(np.asarray(faces)[:,::-1].ravel().tolist());m.CreateSubdivisionSchemeAttr('none')
 return m
def build(stage_file,refs):
 refs=Path(refs).resolve()/'runtime'
 s=Usd.Stage.CreateNew(str(stage_file));s.GetRootLayer().subLayerPaths=[str(refs/'scenes/kitchen_06/scene.usda')]
 G.SetStageUpAxis(s,G.Tokens.z);G.SetStageMetersPerUnit(s,1.)
 # Clear loose fruit and the duplicate turner from the serving area.
 for name in ['Compote','Turner']+['Bramley'+str(i) for i in range(6)]:
  s.OverridePrim('/World/'+name).SetActive(False)
 for p in list(s.Traverse()):
  if p.HasAPI(P.RigidBodyAPI):P.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
  if p.IsA(P.Joint) or p.IsA(P.Scene):p.SetActive(False)
  if p.HasAPI(P.CollisionAPI) and not str(p.GetPath()).startswith('/World/Orchard/'):P.CollisionAPI(p).CreateCollisionEnabledAttr(False)
 g=P.Scene.Define(s,'/Kitchen/Gravity');g.CreateGravityDirectionAttr((0,0,-1));g.CreateGravityMagnitudeAttr(9.81)
 # Author registered PhysX properties explicitly so the identical stage
 # can also be composed and inspected with the packet's offline USD build.
 def properties(prim,schema,values):
  prim.AddAppliedSchema(schema)
  for attr,typ,value in values:prim.CreateAttribute(attr,typ,custom=False).Set(value)
 t=Sdf.ValueTypeNames
 properties(g.GetPrim(),'PhysxSceneAPI',[('physxScene:timeStepsPerSecond',t.UInt,round(1/H)),('physxScene:enableGPUDynamics',t.Bool,False),('physxScene:enableCCD',t.Bool,True),('physxScene:solverType',t.Token,'TGS'),('physxScene:broadphaseType',t.Token,'MBP')])
 def asset(label,model,pos):
  x=G.Xform.Define(s,'/Kitchen/'+label);x.GetPrim().GetReferences().AddReference(str(refs/('assets/en_06e_'+model+'/model.usdc')))
  x.AddTranslateOp().Set(Gf.Vec3d(*pos))
  return x.GetPrim()
 gr=asset('Griddle','comal',ORIGIN)
 for p in list(s.GetPrimAtPath(COMAL).GetChildren()):
  if p.GetName()!='ComalSteel':p.SetActive(False)
 grbody=s.GetPrimAtPath(COMAL);P.RigidBodyAPI(grbody).CreateKinematicEnabledAttr(False);P.MassAPI.Apply(grbody).CreateMassAttr(1.85)
 for k,pos in enumerate(PLATES):
  p=G.Xform.Define(s,DISH[k]);p.AddTranslateOp().Set(Gf.Vec3d(*(pos-[0,0,.009])))
  m=lathe(s,DISH[k]+'/Stoneware',[(.0001,.009),(.067,.009),(.081,.010),(.09,.014),(.100,.019),(.105,.0194),(.106,.018),(.104,.015),(.091,.009),(.068,.004),(.052,.003),(.049,.0003),(.045,.0003),(.044,.003),(.0001,.003)],112)
  bind(m.GetPrim(),material(s,DISH[k]+'/Glaze',(.68,.72,.59) if not k else (.68,.63,.53),.22))
  P.CollisionAPI.Apply(m.GetPrim());P.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('none')
 asset('Rest','stone_rest',REST);asset('Cloth','linen_pad',PAD)
 asset('Turner','slotted_blade',START)
 # Oil and water alter optical roughness on the physical meshes themselves.
 blade_finish=material(s,'/Kitchen/FinishBlade',(.68,.70,.69),.20,.94)
 rest_finish=material(s,'/Kitchen/FinishRest',(.072,.118,.102),.22,.04)
 for path,mat in [(BLADE,blade_finish),(SEAT,rest_finish)]:
  for child in s.GetPrimAtPath(path).GetChildren():
   if child.IsA(G.Gprim) and child.GetName()!='BlackWalnut':bind(child,mat)
 # Separate the flat head finish from the dry handle and climbing neck.
 for name in ('Edge','Shoulder'):
  bind(s.GetPrimAtPath(BLADE+'/'+name),material(s,'/Kitchen/'+name+'Finish',(.68,.70,.69),.24,.94))
 # A 1.5 mm sprung steel head joins the original rising neck gradually.
 # Both renderer and native hull use these exact points.
 for child in s.GetPrimAtPath(BLADE).GetChildren():
  if not child.IsA(G.Mesh) or child.GetName().startswith(('BlackWalnut','Pin')):continue
  mesh=G.Mesh(child);v=np.array(mesh.GetPointsAttr().Get())
  blend=np.clip((.057-v[:,1])/.018,0.,1.)
  v[:,2]-=.42*blend*(v[:,2]+.0013)
  mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v.astype('f')))
 for i in range(9):
  rib=s.GetPrimAtPath(SEAT+'/rib'+str(i))
  bind(rib,material(s,'/Kitchen/RibFinish'+str(i),(.072,.118,.102),.23,.04))
 for i in range(4):
  web=s.GetPrimAtPath(BLADE+'/Web'+str(i))
  bind(web,material(s,'/Kitchen/WebFinish'+str(i),(.68,.70,.69),.20,.94))
 edge=G.Mesh.Get(s,BLADE+'/Edge');pts=np.array(edge.GetPointsAttr().Get())
 # Ground-facing bevel and top face meet at a 0.15 mm cutting lip.
 u=np.clip((pts[:,1]+.048)/.012,0,1);pts[:,2]=-.00130+(pts[:,2]+.00130)*(.055+.945*u)
 edge.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts.astype('f')))
 for i,pos in enumerate(FOOD):
  asset('Maize'+str(i),'tortilla0',pos);underside={}
  for root in FOODS[i]:
   m=G.Mesh.Get(s,root+'/BlisteredMaize');pts=np.array(m.GetPointsAttr().Get())
   x,y,z=pts.T.copy();underside[root]=z<0;r=np.hypot(x,y);theta=np.arctan2(y,x)
   pts[:,0]*=(.98+.035*np.sin(i+3*theta)*np.minimum(1,r/.04))
   # Keep the hinge line continuous across all three sections.
   edge_weight=np.clip((r-.024)/.020,0,1)**2
   pts[:,2]=(.49-.28*edge_weight)*z+(.0025+.00055*np.cos(i+3*theta))*edge_weight
   blister=np.maximum(0,np.cos(238*x+41*y+i)*np.cos(187*y-53*x-.8*i))**5
   pts[:,2]+=np.where(z>0,.00055,-.00016)*blister*(1-edge_weight)
   m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts.astype('f')))
   base=np.array(m.GetDisplayColorAttr().Get());grains=np.sin(x*13501+i)*np.cos(y*11617+i)
   toast=np.maximum(0,np.sin(261*x+2*i)*np.cos(303*y+2*i)+.35*np.sin(483*x-202*y))**2
   color=np.clip(base*np.array([.95,1.10,1.28])*(1+.077*grains[:,None])*(1-.46*np.minimum(1,toast[:,None])),.012,1.)
   m.GetDisplayColorAttr().Set(Vt.Vec3fArray.FromNumpy(color.astype('f')))
   P.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('convexHull')
   seam=s.GetPrimAtPath(root+'/DoughSeam')
   if seam and seam.IsA(P.RevoluteJoint):
    # The baseline rims relaxed less than one degree under their own
    # weight. Retain the measured break loads and allow a softer bend.
    seam.GetAttribute('drive:angular:physics:stiffness').Set(.00020)
    seam.GetAttribute('drive:angular:physics:damping').Set(.0000025)
  from surfaces import grain
  grain(s,Path(stage_file).parent,i,FOODS[i],underside)
 from surfaces import linen
 linen(s,CLOTH)
 # Pressed metal catch channel is attached to the front edge of the griddle.
 for label,center,extent in [('CatchWell',(0,-.193,.002),(.158,.044,.003)),('CatchLip',(0,-.215,.0045),(.158,.002,.007)),('CatchLeft',(-.079,-.193,.0045),(.002,.044,.007)),('CatchRight',(.079,-.193,.0045),(.002,.044,.007))]:
  part=G.Cube.Define(s,COMAL+'/'+label);part.CreateSizeAttr(1);part.AddTranslateOp().Set(Gf.Vec3d(*center));part.AddScaleOp().Set(Gf.Vec3f(*extent));part.CreateDisplayColorAttr([(.064,.057,.05)]);P.CollisionAPI.Apply(part.GetPrim())
 # Four webs, leading edge and shoulder all collide. Preserve the open slots
 # and combine only the small bevel facets at their ends for broadphase cost.
 for child in s.GetPrimAtPath(BLADE).GetChildren():
  if child.GetName().startswith(('Aperture','Pin')):P.CollisionAPI(child).CreateCollisionEnabledAttr(False)
 for label,path,mu in [('CastIron',COMAL,.86),('OiledSteel',BLADE,.155)]+[('Masa'+str(i),'/Kitchen/Maize'+str(i),.41) for i in range(6)]:
  mat=S.Material.Define(s,'/Kitchen/Friction/'+label);api=P.MaterialAPI.Apply(mat.GetPrim());api.CreateDynamicFrictionAttr(mu);api.CreateStaticFrictionAttr(mu+.04);api.CreateRestitutionAttr(0.)
  combine='max' if path==COMAL else ('min' if path==BLADE else 'average')
  properties(mat.GetPrim(),'PhysxMaterialAPI',[('physxMaterial:frictionCombineMode',t.Token,combine)])
  for child in Usd.PrimRange(s.GetPrimAtPath(path)):
   if child.HasAPI(P.CollisionAPI):S.MaterialBindingAPI.Apply(child).Bind(mat,materialPurpose='physics')
 for i,p in enumerate(CRUMBS):
  m=G.Mesh.Define(s,p);rng=np.random.default_rng(610+i);v=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0],[0,0,1.15]])*.0015
  v*=rng.uniform(.69,1.22,(5,3));m.CreatePointsAttr(v.tolist());m.CreateFaceVertexCountsAttr([4,3,3,3,3]);m.CreateFaceVertexIndicesAttr([3,2,1,0,0,1,4,1,2,4,2,3,4,3,0,4]);m.CreateSubdivisionSchemeAttr('none');m.CreateDisplayColorAttr([(.34,.15,.035)])
  m.AddTranslateOp().Set(Gf.Vec3d(*world(CRUMBX-.0045+.0015*i,CRUMBY+.0032*((i%3)-1),.0114)))
  properties(m.GetPrim(),'PhysxRigidBodyAPI',[('physxRigidBody:maxDepenetrationVelocity',t.Float,.12)])
  P.RigidBodyAPI.Apply(m.GetPrim());P.MassAPI.Apply(m.GetPrim()).CreateMassAttr(.000003);P.CollisionAPI.Apply(m.GetPrim());P.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('convexHull')
 for p in Usd.PrimRange(s.GetPrimAtPath('/Kitchen')):
  if p.HasAPI(P.RigidBodyAPI):
   properties(p,'PhysxContactReportAPI',[('physxContactReport:threshold',t.Float,0.)])
   properties(p,'PhysxRigidBodyAPI',[('physxRigidBody:solverPositionIterationCount',t.Int,24 if '/Maize' in str(p.GetPath()) else 12),('physxRigidBody:solverVelocityIterationCount',t.Int,8 if '/Maize' in str(p.GetPath()) else 4),('physxRigidBody:sleepThreshold',t.Float,0.),('physxRigidBody:enableCCD',t.Bool,str(p.GetPath()) in (BLADE,CLOTH) or '/Maize' in str(p.GetPath()))])
  if p.HasAPI(P.CollisionAPI):
   properties(p,'PhysxContactReportAPI',[('physxContactReport:threshold',t.Float,0.)])
   properties(p,'PhysxCollisionAPI',[('physxCollision:contactOffset',t.Float,.00018),('physxCollision:restOffset',t.Float,0.)])
 for p in Usd.PrimRange(s.GetPrimAtPath('/World/Orchard')):
  if p.HasAPI(P.CollisionAPI):properties(p,'PhysxContactReportAPI',[('physxContactReport:threshold',t.Float,0.)])
 s.GetRootLayer().Save()
