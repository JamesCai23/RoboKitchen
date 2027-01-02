"""Native PhysX feedback. All controller outputs are grip forces."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from scene import *
from wiping import surfaces,brush,cross3
INERTIA=(np.array([.00055,.000119,.00058]),np.array([.00018]*3))
COM_SHIFT=(np.array([0,.031,.009]),np.zeros(3))
HANDLE=(np.array([0,.123,.044]),np.zeros(3))
ARMS=(np.array([0.,.035,0.]),np.array([.010,0.,0.]))
CONTACTS=tuple(tuple((hold+arm,hold-arm) for arm in ARMS) for hold in HANDLE)


BODIES=[BLADE,CLOTH,COMAL]+[p for piece in FOODS for p in piece]+CRUMBS
MASS=[.16,.19,1.85]+[m for _ in FOOD for m in (.01846063,.00206338,.00247599)]+[.000003]*len(CRUMBS)
CAPACITY=np.array(MASS)*([490,3500,490]+[2500]*18+[2000]*len(CRUMBS))
def cap(v,n):
 return v*min(1.,n/max(1e-10,float(np.linalg.norm(v))))
class Contacts:
 def __init__(self,sim):
  self.paths={};self.rows=[];self.err=None;self.sub=None;self.sim=sim;self.arrays=None;self.validated=False
 def path(self,k):
  if k not in self.paths:
   from pxr import PhysicsSchemaTools
   self.paths[k]=str(PhysicsSchemaTools.intToSdfPath(k)) if k else 'static'
  return self.paths[k]
 def receive(self,headers,points):
  try:
   for h in headers:
    if not h.num_contact_data:continue
    pair=tuple(self.path(v) for v in (h.actor0,h.actor1,h.collider0,h.collider1))
    for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
     d=points[i];p=d.position;n=d.normal;j=d.impulse;self.rows.append((*pair,(p[0],p[1],p[2]),(n[0],n[1],n[2]),(j[0],j[1],j[2]),d.separation))
  except BaseException as e:self.err=e
 def read(self):
  if self.arrays is not None and self.validated:return self.arrays.read()
  report=self.sim.get_contact_report()
  self.receive(report[0],report[1])
  if self.err:raise self.err
  r,self.rows=self.rows,[]
  if self.arrays is not None and r:
   bulk=self.arrays.read()
   from collections import defaultdict
   def loads(contacts):
    out=defaultdict(lambda:np.zeros(3))
    for a,b,c,d,p,n,j,s in contacts:
     key=tuple(sorted((c,d)))
     out[key]+=np.asarray(j)*(1 if c<d else -1)
    return out
   live=loads(r);fast=loads(bulk)
   if all(np.linalg.norm(live[k]-fast[k])<1.e-5 for k in set(live)|set(fast)):
    self.validated=True;print('Contact tensor verified against native report',len(r),len(bulk),flush=True)
   else:
    self.arrays=None;print('Contact tensor differs from native report; preserving native shape data.',flush=True)
  return r
class Plant:
 def __init__(self,sid,sim,eng,meter,stage):
  import carb
  from pxr import PhysicsSchemaTools as T
  self.sid,self.sim,self.eng,self.meter=sid,sim,eng,meter
  self.keys=[T.sdfPathToInt(k) for k in BODIES];self.xyz=carb.Float3
  self.body_view=None
  native_pose=self.read()
  try:
   import omni.physics.tensors as tensors
   self.sim_view=tensors.create_simulation_view('numpy',sid)
   self.sim_view.set_subspace_roots('/')
   view=self.sim_view.create_rigid_body_view(BODIES)
   order=[view.prim_paths.index(p) for p in BODIES];probe=view.get_transforms()[order]
   if np.max(np.abs(probe[:,:3]-native_pose[:,:3]))>.00001:raise ValueError('tensor origin mismatch')
   self.body_view=view;self.body_order=np.asarray(order)
  except (RuntimeError,ValueError,AttributeError,TypeError,ImportError) as exc:
   print('Using individual native actor readback:',exc,flush=True)
  self.initialize(stage,self.read(),sim)
 def initialize(self,stage,pose,sim):
  self.pose=pose;self.rot=Rotation.from_quat(self.pose[:,3:]);self.frames=self.rot.as_matrix()
  self.vel=np.zeros((len(BODIES),3));self.omega=self.vel.copy()
  self.cooling=1-np.exp(-H*np.array([.0005,.001,.0002]+[.002]*18+[.004]*len(CRUMBS)))
  self.station_by_shape={}
  self.bearings=np.array([[-.022,-.032,-.0013],[.022,-.032,-.0013],[-.022,.024,-.0013],[.022,.024,-.0013]])
  self.step=0;self.last_impulse=np.zeros(3);self.contact_centroid=np.zeros((6,3));self.paths={k:j for j,k in enumerate(BODIES)}
  self.temp=np.array([23.,20.,63.]+[51.-i*.35 for i in range(6) for _ in range(3)]+[46.]*len(CRUMBS))
  self.oil=np.array([.037,.156,0.]);self.loads=[];self.contacts=[]
  self.force=np.zeros(6);self.edge=0.;self.load=0.;self.wipe=0.;self.tear=0.;self.bend=np.zeros((6,2));self.scraped=set()
  self.food_contact=np.zeros(6);self.wipe_slide=0.;self.rest_contact=False;self.rest_support=0.;self.rest_ribs=set()
  self.hinges=np.array([[.001749,-.030,0.],[-.000865,.030,0.]])
  self.load_geometry(stage)
  self.breaks=[]
  self.break_sub=None
  # Keep the native 2.8 N / .034 Nm revolute joint as the only bond.
  # The joint can break even if gravity brings the faces back together.
  if hasattr(sim,'get_simulation_event_stream_v2'):
   from omni.physx.bindings import _physx as pb
   def joint_event(event):
    if int(event.type)!=int(pb.SimulationEvent.JOINT_BREAK):return
    data=event.payload
    name=str(data)
    try:
     from pxr import PhysicsSchemaTools
     token=data['jointPath']
     name=str(PhysicsSchemaTools.decodeSdfPath(*token)) if isinstance(token,(list,tuple)) else str(PhysicsSchemaTools.intToSdfPath(token))
    except Exception:pass
    self.breaks.append(dict(observed_step=self.step+1,path=name))
   if hasattr(pb,'SimulationEvent') and hasattr(pb.SimulationEvent,'JOINT_BREAK'):
    self.break_sub=sim.get_simulation_event_stream_v2().create_subscription_to_pop(joint_event)
  self.pad_water=18.;self.capacity=CAPACITY.copy();self.water_T=np.array([20.,20.]);self.film_water=np.zeros(2);self.rinse_flow=0.;self.work_J=np.zeros(len(BODIES))
  self.station_T=np.array([22.,22.,22.]);self.station_C=np.array([440.,410.,410.])
  self.grease_sites,self.site_shapes=surfaces(stage)
  self.ribs=set(self.site_shapes[1])
  self.water_sites=[np.zeros(len(s)) for s in self.grease_sites]
  self.grease=[]
  for j,sites in enumerate(self.grease_sites):
   weights=1+.32*np.sin(51*sites[:,0]+27*sites[:,1])
   self.grease.append(weights*self.oil[j]/sum(weights))
  self.reset_grease=[v.copy() for v in self.grease];self.zone_epoch=-1;self.layers=[0,0];self.food_oil=np.full(6,.018);self.hand_food=0.;self.links=set();self.support_history=[]
 def read(self):
  if self.body_view is not None:return self.body_view.get_transforms()[self.body_order].astype(np.float64)
  rows=[]
  for path in BODIES:
   d=self.eng.get_rigidbody_transformation(path)
   if not d['ret_val']:raise RuntimeError('unavailable rigid actor '+path)
   rows.append((*d['position'],*d['rotation']))
  return np.array(rows)
 def apply(self,i,f,p):
  if np.linalg.norm(f)>75.:raise ValueError('grip force exceeds limit')
  self.sim.apply_force_at_pos(self.sid,self.keys[i],self.xyz(*f),self.xyz(*p),'Force');self.loads.append((i,p.tolist(),f.tolist()))
 def grip(self,i,target,angle,velocity):
  R=self.frames[i];delta=target-self.pose[i,:3]
  # Feather the tool at contact using a finite wrist impedance.
  supported=np.minimum(self.food_contact,.30) if i==0 else None
  carried=float(supported.sum()) if i==0 else 0.
  F=cap((delta*430+(velocity-self.vel[i])*11)+[0,0,MASS[i]*9.81+carried],17.)
  pitch,yaw=angle if np.ndim(angle) else (angle,0.)
  wanted=Rotation.from_rotvec([0.,0.,yaw])*Rotation.from_rotvec([pitch,0.,0.])
  err=(wanted*self.rot[i].inv()).as_rotvec()
  inertia=INERTIA[i]
  tau=cap(R@(inertia*(R.T@(920*err-40*self.omega[i]))),.34)
  com=COM_SHIFT[i];hold=HANDLE[i]
  if carried>0:
   # Cancel the measured bearing moment about the actual steel COM.
   # This acts only through the wrist and vanishes on loss of support.
   lever=self.contact_centroid-(self.pose[i,:3]+R@com)
   correction=np.array([supported@lever[:,1],-supported@lever[:,0],0.])
   tau=cap(tau+correction,.34)
  pos=self.pose[i,:3];self.apply(i,F,pos+R@hold)
  tq=R.T@tau-cross3(hold-com,R.T@F)
  # Opposing loads are confined to the grip. Zero net translation.
  for (plus,minus),f in zip(CONTACTS[i],(np.array([-tq[2],0,tq[0]])/.070,np.array([0,0,-tq[1]])/.020)):
   self.apply(i,R@f,pos+R@plus);self.apply(i,-R@f,pos+R@minus)
 def pre(self,cmd,velocity=None):
  self.loads=[];self.hand_food=0.
  for i,target,angle in cmd:
   if i<2:self.grip(i,target,angle,velocity.get(i,0.) if velocity else 0.)
   else:
    # Named external intervention, with its actual force application point.
    point=self.pose[i,:3]+self.rot[i].apply(angle)
    self.apply(i,target,point)
    if 3<=i<21:self.hand_food+=float(np.linalg.norm(target))
 def post(self):
  old=self.pose;oldframes=self.frames
  self.pose=self.read();self.rot=Rotation.from_quat(self.pose[:,3:]);self.frames=self.rot.as_matrix()
  self.vel=(self.pose[:,:3]-old[:,:3])/H
  self.omega=Rotation.from_matrix(self.frames@oldframes.transpose(0,2,1)).as_rotvec()/H
  load_work=[]
  if self.loads:
   indices,points,forces=zip(*self.loads)
   indices=np.asarray(indices);points=np.asarray(points)
   local=np.einsum('nji,nj->ni',oldframes[indices],points-old[indices,:3])
   end=self.pose[indices,:3]+np.einsum('nij,nj->ni',self.frames[indices],local)
   work=np.einsum('ni,ni->n',forces,end-points)
   np.add.at(self.work_J,indices,work);load_work=work.tolist()
  events=self.meter.read();self.contacts=events;self.rinse_flow=0.;self.links=set();self.rest_contact=False;self.rest_support=0.;self.rest_ribs=set();self.wipe=0.;self.wipe_slide=0.;acts=[];self.food_contact.fill(0);self.contact_centroid.fill(0);motion={}
  # Native twist at each contact, expressed about the island origin.
  angular=self.omega
  linear=self.vel-np.cross(angular,self.pose[:,:3]-ORIGIN)
  temp=self.temp.tolist();station_T=self.station_T.tolist()
  capacity=self.capacity.tolist();station_C=self.station_C.tolist()
  for a,b,c,d,pos,n,j,sep in events:
   J=math.sqrt(j[0]*j[0]+j[1]*j[1]+j[2]*j[2])
   i,k=self.paths.get(a),self.paths.get(b)
   if J<=1.e-10:continue
   if abs(j[2])>1.e-8:
    lower=b if j[2]>0 else a;upper=a if j[2]>0 else b
    self.links.add((upper,lower))
   if i is None or k is None:
    actor,collider,moving=(a,c,k) if i is None else (b,d,i)
    if collider not in self.station_by_shape:
     self.station_by_shape[collider]=0 if actor==SEAT else next((idx for idx,path in enumerate(DISH,1) if collider.startswith(path+'/')),None)
    station=self.station_by_shape[collider]
    if moving is not None and station is not None:
     # ~2 W/K per newton of actual normal load distributes the
     # effective contact area over the manifold. Small sections remain
     # bounded by both finite heat capacities in each substep.
     exchange=min(2.0*J,.65*H,1./(1./capacity[moving]+1./station_C[station]))
     heat=(temp[moving]-station_T[station])*exchange
     temp[moving]-=heat/capacity[moving];station_T[station]+=heat/station_C[station]
   if i is not None and k is not None:
    exchange=min(2.0*J,.65*H,1./(1./capacity[i]+1./capacity[k]))
    energy=(temp[i]-temp[k])*exchange
    temp[i]-=energy/capacity[i];temp[k]+=energy/capacity[k]
   if a==BLADE or b==BLADE:
    other=b if a==BLADE else a
    if other in self.paths and 3<=self.paths[other]<21:
     fi=(self.paths[other]-3)//3
     upward=j[2] if a==other else -j[2]
     if upward>0 and (c if a==BLADE else d) in self.bearing_shapes:
      self.food_contact[fi]+=upward/H
      self.contact_centroid[fi]+=np.asarray(pos)*(upward/H)
    if other==SEAT:
     upward=j[2] if a==BLADE else -j[2]
     if upward>0:
      self.rest_contact=True;self.rest_support+=upward/H;self.rest_ribs.add(d if a==BLADE else c)
    if other in CRUMBS:self.scraped.add(other)
   if a in (BLADE,CLOTH) or b in (BLADE,CLOTH):
    key=(a,b)
    if key not in motion:
     idle=(0.,0.,0.)
     va=linear[i] if i is not None else idle;vb=linear[k] if k is not None else idle
     wa=angular[i] if i is not None else idle;wb=angular[k] if k is not None else idle
     motion[key]=(np.subtract(va,vb),np.subtract(wa,wb))
    (vx,vy,vz),(wx,wy,wz)=motion[key]
    x,y,z=pos[0]-ORIGIN[0],pos[1]-ORIGIN[1],pos[2]-ORIGIN[2]
    vx+=wy*z-wz*y;vy+=wz*x-wx*z;vz+=wx*y-wy*x
    normal_v=vx*n[0]+vy*n[1]+vz*n[2]
    speed=math.sqrt(max(0.,vx*vx+vy*vy+vz*vz-normal_v**2))
    acts.append([J,pos[0],a,b,speed])
  self.temp[:]=temp;self.station_T[:]=station_T
  brush(self,events)
  # Exchange heat between the finite water dose and its wetted substrate.
  for ix in np.flatnonzero(self.film_water):
   substrate=self.temp[0] if ix==0 else self.station_T[0]
   cf=self.film_water[ix]*4.18;cs=self.capacity[0] if ix==0 else self.station_C[0]
   heat=(substrate-self.water_T[ix])*(1-np.exp(-H*5.))/(1/cf+1/cs)
   self.water_T[ix]+=heat/cf
   if ix==0:self.temp[0]-=heat/cs
   else:self.station_T[0]-=heat/cs
  for i in np.flatnonzero(self.food_contact):
   slip=np.linalg.norm(self.vel[3+3*i,:2]-self.vel[0,:2])
   amount=self.food_oil[i]*(1-np.exp(-H*slip*self.food_contact[i]*.8))
   self.food_oil[i]-=amount
   if amount>0:
    contact=self.contact_centroid[i]/self.food_contact[i]
    local=(contact-self.pose[0,:3])@self.frames[0]
    distance=(self.grease_sites[0][:,:2]-local[:2])/[.009,.014]
    weights=np.exp(-.5*np.einsum('ij,ij->i',distance,distance))
    self.grease[0]+=amount*weights/max(weights.sum(),1.e-30)
    self.oil[0]=self.grease[0].sum()
  self.temp+=(22-self.temp)*self.cooling
  self.load=float(self.food_contact.max())
  pieces=self.pose[3:21].reshape(6,3,7)
  orientations=self.frames
  rot=orientations[3:21].reshape(6,3,3,3)
  nonzero=self.food_contact>0
  self.contact_centroid[nonzero]/=self.food_contact[nonzero,None]
  self.underlap_mm.fill(0.)
  for lot in np.flatnonzero(nonzero):
   self.underlap_mm[lot]=1000.*self.bearing_length(lot)
  self.edge=float(self.underlap_mm.max())
  core_anchor=pieces[:,0,None,:3]+np.einsum('nij,kj->nki',rot[:,0],self.hinges)
  rim_anchor=pieces[:,1:,:3]+np.einsum('nkij,kj->nki',rot[:,1:],self.hinges)
  self.gaps=1000.*np.linalg.norm(core_anchor-rim_anchor,axis=2)
  self.tear=max(self.tear,float(self.gaps.max()))
  relative=rot[:,0,None].transpose(0,1,3,2)@rot[:,1:]
  self.bend=Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec()[:,0].reshape(6,2)
  self.step+=1;self.support_history=(self.support_history+[self.links])[-3:]
  return {'n':self.step,'contacts':events,'forces':self.loads,'load_work_J':load_work,'body_xyz_xyzw_f32le':self.pose.astype('<f4').tobytes(),'events':acts,'rinse_g_s':self.rinse_flow,'wipe_work':self.wipe_slide,
          'wipe_N':float(self.wipe),'wipe_pairs':self.wipe_pairs,'pad_rear_in_blade_mm':self.rear_mm,
          'water_transfer_g':self.wipe_delta.tolist(),'oil_removed_g':self.removed.tolist(),
          'water_g':[self.pad_water,*self.film_water.tolist()],'oil_g':self.oil.tolist(),
          'seam_gap_mm':self.gaps.tolist(),'breaks':list(self.breaks),'food_N':self.food_contact.tolist(),'bend_rad':self.bend.tolist()}
 def load_geometry(self,stage):
  from scipy.spatial import ConvexHull
  self.food_hulls=[]
  for actor in BODIES[3:21]:
   mesh=G.Mesh.Get(stage,actor+'/BlisteredMaize')
   vertices=np.asarray(mesh.GetPointsAttr().Get(),dtype=np.float64)
   hull=ConvexHull(vertices)
   faces=hull.simplices
   edges=np.unique(np.sort(np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1),axis=0)
   indices,compact=np.unique(edges,return_inverse=True)
   self.food_hulls.append((vertices[indices],compact.reshape(-1,2)))
  edge_points=np.asarray(G.Mesh.Get(stage,BLADE+'/Edge').GetPointsAttr().Get())
  shoulder=np.asarray(G.Mesh.Get(stage,BLADE+'/Shoulder').GetPointsAttr().Get())
  self.head_min=edge_points.min(0);self.head_max=shoulder.max(0)
  self.bearing_shapes={BLADE+'/'+name for name in ['Edge','Shoulder','Web0','Web1','Web2','Web3']}
  self.underlap_mm=np.zeros(6)
 def bearing_length(self,lot):
  # Section the three measured maize hulls in the blade frame at the
  # lateral center of pressure. Bound the depth of insertion by the
  # actual tip and shoulder. A bearing impulse is required by the caller.
  blade=self.frames[0];origin=self.pose[0,:3];center=3+3*lot
  lateral=((self.contact_centroid[lot]-origin)@blade)[0]
  if not self.head_min[0]<=lateral<=self.head_max[0]:return 0.
  if ((self.pose[center,:3]-origin)@blade)[2]<=0:return 0.
  spans=[]
  for panel in range(3):
   points,edges=self.food_hulls[3*lot+panel]
   i=center+panel
   local=points@(self.frames[i].T@blade)+(self.pose[i,:3]-origin)@blade
   left=local[edges[:,0],:2];right=local[edges[:,1],:2]
   crosses=(left[:,0]>lateral)!=(right[:,0]>lateral)
   if not np.any(crosses):continue
   l=left[crosses];r=right[crosses]
   y=l[:,1]+(lateral-l[:,0])*(r[:,1]-l[:,1])/(r[:,0]-l[:,0])
   lo=max(self.head_min[1],y.min());hi=min(self.head_max[1],y.max())
   if hi>lo:spans.append((lo,hi))
  end=self.head_min[1];covered=0.
  for lo,hi in sorted(spans):
   covered+=max(0.,hi-max(lo,end));end=max(end,hi)
  return covered
 def zones(self):
  if self.zone_epoch==self.step:return self.zone_cache
  def group(actor):
   if actor in self.paths:
    index=self.paths[actor]
    if 3<=index<21:return (index-3)//3
   for dish in DISH:
    if actor==dish or actor.startswith(dish+'/'):return dish
   return actor
  edges={(group(a),group(b)) for links in self.support_history[-2:]+[self.links] for a,b in links}
  zones=[]
  for i in range(6):
   p=self.pose[3+3*i,:3];seen={i};pending=[i]
   while pending:
    above=pending.pop()
    for a,b in edges:
     if a==above and b not in seen:
      seen.add(b)
      if type(b)==int:pending.append(b)
   name='air'
   if COMAL in seen and max(abs(p[:2]-self.pose[2,:2]))<.171:name='griddle'
   for j,dish in enumerate(PLATES):
    if DISH[j] in seen and np.linalg.norm(p[:2]-dish[:2])<.061 and -.002<p[2]-dish[2]<.030 and max(abs(self.vel[3+i*3]))<.05:name='plate_'+'ab'[j]
   zones.append(name)
  def depth(i,dish):
   parents=[b for a,b in edges if a==i and isinstance(b,int) and b!=i and self.pose[3+3*i,2]>self.pose[3+3*b,2]]
   candidates=[1] if (i,dish) in edges else []
   candidates.extend(1+d for b in parents if (d:=depth(b,dish))>0)
   return max(candidates,default=0)
  self.layers=[max((depth(i,d) for i,z in enumerate(zones) if z=='plate_'+'ab'[j]),default=0) for j,d in enumerate(DISH)]
  self.zone_epoch=self.step;self.zone_cache=zones
  return zones
 def values(self):
  zone=self.zones();p=self.pose[0,:3];d=p-REST
  # Two web strips span several slotted rest ribs. Measure underside
  # separation at front and rear bearing zones in the current rigid pose.
  relative=self.bearings@self.frames[0].T+d
  gap=max(abs(d[0])-.032,abs(d[1])-.030,float(np.abs(relative[:,2]-.010).max()))
  crumbs=sum(any(c in CRUMBS and c in self.scraped and ('/CatchWell' in col or '/CatchWell' in col2) and np.linalg.norm(self.vel[self.paths[c]])<.025 for a,b,col,col2,_,_,_,_ in self.contacts if c in (a,b)) for c in CRUMBS)
  return dict(griddle_count=zone.count('griddle'),plate_a_count=zone.count('plate_a'),plate_b_count=zone.count('plate_b'),plate_a_layers=self.layers[0],plate_b_layers=self.layers[1],blade_oil_g=self.oil[0],rest_oil_g=self.oil[1],crumbs_collected_g=crumbs*.003,edge_under_mm=self.edge,blade_load_N=self.load,wipe_N=self.wipe,rest_gap_mm=1000*gap,rest_support_N=self.rest_support,rest_contact_patches=len(self.rest_ribs),rest_tilt_deg=np.rad2deg(np.arccos(np.clip(self.rot[0].as_matrix()[2,2],-1,1))),griddle_tilt_deg=np.rad2deg(np.arccos(np.clip(self.rot[2].as_matrix()[2,2],-1,1))),hand_food_N=self.hand_food,largest_tear_mm=self.tear)
