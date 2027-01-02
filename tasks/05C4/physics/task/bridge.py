# Jittered equal-mass parcels with non-periodic azimuth, seeded at reset.
# A parcel leaving the outlet is replaced by new inflow at the pan. The
# advected height determines which thermal control volume it samples.

class Display:
 def __init__(self,stage,local,out):
  self.stage=stage;self.last={};self.old=None
  self.ops={};self.scales={};self.contraction={};self.spread=set()
  for n in names:
   if n=='knife' and not local:continue
   p=stage.GetPrimAtPath(ST+'/'+n)
   if p.HasAPI(UsdPhysics.RigidBodyAPI):raise ValueError('second owner '+n)
   self.ops[index(n)]=(p.GetAttribute('xformOp:translate'),p.GetAttribute('xformOp:rotateXYZ'))
   if index(n) in beef:self.scales[index(n)]=UsdGeom.Xformable(p).AddScaleOp()
  self.mesh=[];self.gates={};self.attrs={};self.live={};self.kinematics=np.full_like(home,np.nan)
  self.appearance={};self.poses={};self.signature={}
  from grips import Heads
  self.tips=Heads(stage,ST)
  self.drop=index('drop0')
  for m,(n,k,g) in enumerate(MODEL['info']):
   prim=stage.GetPrimAtPath(f'{ST}/{n}/{k}_{m}')
   if not prim:raise RuntimeError(f'missing mesh {m}')
   if g and k in ('chuck','oyster','pin','mat'):
    # Opposite surfaces occupy the same internal material interface
    # while bonded. Opening the cut physically exposes the two faces.
    UsdGeom.Imageable(prim).MakeVisible()
   elif g and not g.startswith('wing') and g!='liquid':
    self.gates.setdefault(g,[]).append((prim.GetAttribute('visibility'),index(n),m))
   self.mesh.append(prim)
   if k in ('chuck','oyster','pin','mat','butter','foil','jus','silicone') or n=='tongs' or g in ('liquid','pool'):
    self.attrs.setdefault(index(n),[]).append((m,prim.GetAttribute('points'),prim.GetAttribute('primvars:displayColor'),k))
  from mist import Mist,SkilletVolume
  self.cloud=Mist(stage,ST) if local else SkilletVolume(stage,ST,out/'condensate')
  self.mist=np.zeros(12);self.rise=0.
  self.finish={name:stage.GetPrimAtPath(ST+'/Looks/'+name+'/Surface').GetAttribute('inputs:roughness') for name in ('chuck','pin','oyster')}
  self.coats={};self.wetness={}
  for name in self.finish:
   base=ST+'/Looks/'+name
   read=UsdShade.Shader.Define(stage,base+'/Wetting')
   read.CreateIdAttr('UsdPrimvarReader_float')
   read.CreateInput('varname',Sdf.ValueTypeNames.String).Set('liquidCoverage')
   read.CreateInput('fallback',Sdf.ValueTypeNames.Float).Set(0.)
   surf=UsdShade.Shader(stage.GetPrimAtPath(base+'/Surface'))
   surf.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).ConnectToSource(read.ConnectableAPI(),'result')
   surf.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.13)
  for j in beef+fungi:
   body=stage.GetPrimAtPath(ST+'/'+names[j])
   self.coats[j]=UsdGeom.PrimvarsAPI(body).CreatePrimvar('liquidCoverage',Sdf.ValueTypeNames.Float,'constant')
  self.gloss={}
  self.cam=UsdGeom.Camera(stage.GetPrimAtPath(ST+'/TaskView'))
  self.view=self.cam.GetPrim().GetAttribute('xformOp:transform')
  self.temp=stage.GetPrimAtPath(ST).CreateAttribute('sensor:surfaceC',Sdf.ValueTypeNames.FloatArray)
  self.chuck=None;self.fungi=None
  if not local:
   from chuck import Chuck,Fungi
   from mist import PanFilm
   self.chuck=Chuck(stage,ST,MODEL,beef,names)
   self.fungi=Fungi(stage,ST,MODEL,fungi,names)
   self.film=PanFilm(stage,ST,MODEL)
   from scoop import SpoonFilm
   self.carried=SpoonFilm(stage,ST)
   from finish import Finish
   self.served=Finish(stage,ST)
   self.vessels={n:index(n) for n in self.film.liquids}
 def sync(self,w,s):
  with Usd.EditContext(self.stage,self.stage.GetSessionLayer()):self.update(w,s)
 def update(self,w,s):
  view=w.camera;at=Gf.Vec3d(*view[:3]);d=Gf.Vec3d(*map(float,view[4:])).GetNormalized()
  mat=Gf.Matrix4d().SetLookAt(at+d*2,at,Gf.Vec3d(0,0,1)).GetInverse()
  with Sdf.ChangeBlock():
   self.tips.update(w)
   if self.chuck:
    self.chuck.update(s,w);self.fungi.update(s,w);self.served.update(w);self.film.update(w,s,self.vessels);self.carried.update(w)
   if self.old!=list(view):
    self.view.Set(mat);self.cam.GetHorizontalApertureAttr().Set(10*view[3]);self.cam.GetVerticalApertureAttr().Set(10*view[3]*9/16);self.old=list(view)
   self.temp.Set(Vt.FloatArray.FromNumpy(w.temp.astype('f')))
   # Shared surface finish follows browning, lipid pickup and deposited film.
   wet=w.fat[fungi].mean()
   for name,value in [('chuck',.32+.11*s[beef,15].mean()-.29*s[beef,16].mean()),('pin',.4-.19*wet),('oyster',.53-.29*wet)]:
    val=round(float(value),2)
    if val!=self.gloss.get(name):
     self.finish[name].Set(val);self.gloss[name]=val
   for j,coat in self.coats.items():
    # Reduced wettable area: meat receives its own measured splash,
    # mushroom surfaces retain lipids according to pan contact.
    val=float(s[j,16])
    if self.wetness.get(j)!=val:
     coat.Set(val)
     self.wetness[j]=val
   origin=(*map(float,w.burner),float(w.pos(w.zone)[2]+.029))
   if self.rise!=w.rise or origin!=self.cloud.origin or not np.array_equal(w.mist,self.mist):
    self.mist=w.mist.copy()
    self.rise=w.rise
    self.cloud.update(origin,w.mist_sources,w.mist_centres,w.rise,w.t)
   x=w.q.copy();x[self.drop:,:3]=s[self.drop:,:3]
   changed=np.flatnonzero(~np.all(np.abs(x-self.kinematics)<1.e-9,axis=1))
   for j in changed:
    if j not in self.ops:continue
    tr,rot=self.ops[j];r=x[j]
    tr.Set(Gf.Vec3d(*r[:3].tolist()))
    rot.Set(Gf.Vec3f(*np.degrees(r[[3,5,4]]).tolist()))
   self.kinematics[changed]=x[changed]
   mat_state=np.round(s[:,13:22],5)
   mat_state[beef,:6]=np.round(s[beef,13:19],3)
   mat_state[beef,7:]=0
   mat_state[fungi,2:4]=np.round(400*s[fungi,15:17])
   if self.chuck:self.lens.update_blade(s)
   else:thermal=np.round(np.clip(s[beef,41:62],30,77),1)
   for j,op in self.scales.items():
    shrink=float(s[j,15])
    if self.contraction.get(j)!=shrink:
     op.Set(Gf.Vec3f(1-.05*shrink,1-.07*shrink,1-.06*shrink))
     self.contraction[j]=shrink
   # Intact interfaces share a physical parent and are completely hidden.
   # Upload a newly exposed interface with its current geometry on fracture.
   for j,attrs in self.attrs.items():
    if j>=self.drop and s[j,15]==0:continue
    if self.chuck and j in self.scales:
     # The native shader receives its own full heat/seasoning update above.
     # Keep each exact point buffer until the blade changes that mesh.
     if s[j,64]:scale=1-s[j,15]*np.array([.05,.07,.06],'f')
     for m,points,_,kind in attrs:
      assert kind=='chuck'
      if s[j,64]:
       sig=(self.lens.revision[m],s[j,15])
       if self.live.get(m)==sig:continue
       self.live[m]=sig
       p=self.lens.loaded[m]/scale
       self.spread.add(m)
      elif m in self.spread:
       self.spread.remove(m)
       first,last=self.lens.args[0][m,:2]
       p=np.ascontiguousarray(self.lens.args[1][first:last,:3])
      else:continue
      if m not in self.poses or not np.array_equal(p,self.poses[m]):
       self.poses[m]=p
       points.Set(Vt.Vec3fArray.FromNumpy(p))
     continue
    sig=s[j,15:16].tobytes() if self.fungi and j in fungi else mat_state[j].tobytes()
    if names[j].startswith('E0'):sig+=s[j,20:26].tobytes()
    if names[j].startswith('E'):sig+=s[j,9:12].tobytes()+s[j,26:54].tobytes()
    if j in (index('pan'),index('bowl')):sig+=s[j,34:49].tobytes()
    if j in beef:
     sig+=thermal[j-beef[0]].tobytes()+np.round(np.clip(s[j,101:122],30,100),1).tobytes()
    if s[j,64]!=0:sig+=s[j,64:77].tobytes()
    for m,points,colour,k in attrs:
     g=MODEL['info'][m][2]
     if g and g not in ('parcel','liquid','pool','wing1','wing2') and g not in w.broken and not (s[j,64]!=0 or m in self.spread):continue
     if self.live.get(m)==sig:continue
     self.live[m]=sig
     native_material=self.chuck and k in ('chuck','oyster','pin')
     p,c=self.lens.surface(m,s,with_colour=not native_material)
     if j in self.scales:
      # Affine contraction belongs to the parent. Only a loaded blade
      # changes the local shape and requires a new triangle buffer.
      if s[j,64]!=0:
       p/=1-s[j,15]*np.array([.05,.07,.06],'f')
       points.Set(Vt.Vec3fArray.FromNumpy(p));self.spread.add(m)
      elif m in self.spread:
       first,last=self.lens.args[0][m,:2]
       rest=np.ascontiguousarray(self.lens.args[1][first:last,:3])
       points.Set(Vt.Vec3fArray.FromNumpy(rest));self.spread.remove(m)
     else:
      if m not in self.poses or not np.array_equal(self.poses[m],p):
       self.poses[m]=p;points.Set(Vt.Vec3fArray.FromNumpy(p))
      if s[j,64]!=0:self.spread.add(m)
      else:self.spread.discard(m)
     if not native_material and k in ('chuck','oyster','pin','jus','oil') and (m not in self.appearance or not np.array_equal(self.appearance[m],c)):
      self.appearance[m]=c;colour.Set(Vt.Vec3fArray.FromNumpy(c))
   for g,entries in self.gates.items():
    for attr,j,m in entries:
     on=s[j,20]>1.e-5 if g=='pool' else s[j,15]>0 if g=='parcel' else s[j,18]>0 if g=='flame' else g in w.broken
     key=m
     if self.last.get(key,False)!=on:
      attr.Set('inherited' if on else 'invisible');self.last[key]=on
