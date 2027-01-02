"""03P two-order spinner. SI, mL, Celsius and seconds."""
from math import pi,sin,cos,sqrt,exp,atan2
import numpy as np
from . import bed, blade
STEPS=4
DT=.05/STEPS
G=9.81
TABLE=.91
PERIOD=16.2
DURATION=33.8
BOWL=np.array([.714,-1.428,.934])
LID=np.array([1.010,-1.428,.934])
RINSE=np.array([1.009,-1.040,.928])
NOZZLE=np.array([1.03,-1.04,1.141])
DOCK=BOWL+np.array([0.,0.,.012])
SEAT=BOWL+np.array([0.,0.,.118])
STAND=np.array([BOWL[0],RINSE[1],RINSE[2]])
HEAD=np.array([[1.333,-1.581,TABLE],[1.35,-.933,TABLE]])
BOX=np.array([[.702,-1.733,TABLE],[.996,-1.733,TABLE]])
PATH={'rotor':'/Wash/Colander/basket','lid':'/Wash/Cover/spinner_lid','receiver':'/Wash/Receiver/outer_bowl','tap':'/World/Lever0'}
M={'rotor':.256,'lid':.164}
COM={'rotor':.040,'lid':.013}
RACE_R=.105
PROJECTION=.00135
MU_S=1.04
MU_D=.88
AZ=np.arange(8)*pi/4.
def cap(f,n):
 return f*min(1.,n/max(1.e-12,np.linalg.norm(f)))
def step(u):
 u=max(0.,min(1.,u))
 return u*u*(3.-2.*u)
high=np.array([0.,0.,.188])
basket_path=[(0.,RINSE),(5.12,RINSE),(5.71,STAND),(6.15,STAND+high),(6.83,DOCK+high),(7.32,DOCK),(12.49,DOCK),(13.02,DOCK+high),(13.66,STAND+high),(14.12,STAND),(15.37,STAND),(15.91,RINSE)]
lid_path=[(0.,LID),(6.93,LID),(7.37,LID+high),(7.94,SEAT+high*.38),(8.30,SEAT),(11.62,SEAT),(12.06,SEAT+high*.5),(12.62,LID+high),(13.10,LID)]
def rot(q):
 x,y,z,w=q
 return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
 [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
 [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
def turn(v):
 return atan2(sin(v),cos(v))
def direction(phi):
 return np.stack((np.cos(phi),np.sin(phi)),axis=-1)
def radial(p,angles,rr,z):
 x=np.tile(p,(len(angles),1))
 x[:,:2]+=direction(angles)*rr;x[:,2]+=z
 return x
class Wrenches:
 def __init__(self,sim,interface,sid,ids,case):
  self.sim=sim;self.engine=interface;self.sid=sid;self.ids=ids;self.case=case
  self.xyz={};self.events=[];self.total={k:0. for k in ids}
  self.read()
  self.omega=0.;self.drive=0.;self.pre_omega=0.;self.pre_load=0.
 def read(self):
  for k in self.ids:
   r=self.engine.get_rigidbody_transformation(PATH[k])
   assert r['ret_val'],PATH[k]
   p=np.array([r['position'][i]for i in range(3)])
   q=np.array([r['rotation'][i]for i in range(4)])
   A=rot(q);v,w=np.zeros(3),np.zeros(3)
   if k in self.xyz:
    old,_,B,*_=self.xyz[k]
    v=(p-old)/DT
    D=A@B.T;w=np.array([D[2,1]-D[1,2],D[0,2]-D[2,0],D[1,0]-D[0,1]])/(2*DT)
    w[2]=atan2(D[1,0],D[0,0])/DT
   self.xyz[k]=(p,q,A,v,w)
  self.omega=self.xyz['rotor'][4][2]
 def apply(self,k,F,T,kind):
  p,q,A,v,w=self.xyz[k];x=p+A[:,2]*COM.get(k,0.)
  if np.any(F):self.sim.apply_force_at_pos(self.sid,self.ids[k],tuple(F),tuple(x))
  if np.any(T):self.sim.apply_torque(self.sid,self.ids[k],tuple(T))
  work=float((F@v+T@w)*DT)
  self.events.append((kind,k,x,F,T,work));self.total[k]+=work
 def gaps(self):
  a=self.xyz['rotor'][0];b=self.xyz['lid'][0]
  return float(np.linalg.norm((b-a)[:2])),float(b[2]-a[2]-.106),float(np.linalg.norm(a-DOCK))

class Greens:
 """Leaf petioles are point-mass DOFs. The blade bends about the rib.
 The normal and traction impulses react back onto the slotted bed."""
 def __init__(self,case,planes):
  self.planes=planes
  self.case=case;rng=np.random.default_rng(314159)
  self.theta=np.r_[AZ+np.array([.01,-.02,.047,-.033,.015,-.01,.023,-.022]),AZ+.28]
  self.origins=np.repeat(np.arange(2),8)
  self.root=np.vstack([radial(o,self.theta[i*8:i*8+8],.014,.011)for i,o in enumerate(HEAD)])
  self.home=self.root.copy();self.vel=np.zeros_like(self.root)
  self.mass=rng.uniform(.0061,.0084,16)
  self.water=np.zeros(16);self.temperatures=rng.uniform(19.3,20.6,16)
  self.dirt=np.tile([.029,.009,.022,.014,.026,.018,.024,.012],2)
  self.start_grit=self.dirt.copy()
  self.joined=np.ones(16,bool);self.angle=self.theta.copy()
  self.fold=rng.uniform(1.06,1.33,16)
  self.rest=self.fold.copy();self.bend=np.zeros(16)
  self.wet_edge=np.zeros(16)
  self.in_basket=np.zeros(16,bool)
  self.picked=np.zeros(16,bool);self.ef=np.zeros(16)
  self.carried=np.zeros(16,bool);self.box=np.full(16,-1,int)
  self.reaction=np.zeros(3);self.moment=np.zeros(3)
  self.carry_mass=.0;self.lid_load=.0;self.gate=0.;self.gate_speed=0.
  self.pin_contacts=[];self.pin_gap=0.
  self.rinse=self.pool=self.drain=self.waste=self.torn=self.lost_grit=0.
  self.q=self.outflow=self.expelled=self.hits=self.elastic=0.
  self.shed=np.zeros(16);self.box_water=[0.,0.]
  self.cup_temp=21.1;self.basin_temp=21.5;self.pool_temp=21.
  self.attachment=np.zeros(16);self.grips=[];self.rootloads=[];self.stops=[];self.rests=[]
  self.outgoing={}
  self.latch=0.
  self.supported=np.zeros(16,dtype=bool)
 def landing(self,i,p,v,m,desired):
  """A downward crossing of an actual floor is required for service."""
  next_p=p+DT*v
  if v[2]<0 and next_p[2]<.937:
   x,y=next_p[:2]
   for path,left,right,back,front,height in self.planes:
    level=height+.001
    if not (left<=x<=right and back<=y<=front and next_p[2]<=level<=p[2]+1.e-7):continue
    old=v.copy()
    self.hits+=.5*m*min(v[2]+G*DT,0.)**2
    # Inelastic landing, Coulomb sliding friction at the contact.
    v[:2]*=max(0.,1.-.58*abs(v[2])/max(1.e-12,np.linalg.norm(v[:2])))
    next_p[2]=level;v[2]=0.
    self.supported[i]=True
    self.rests.append(dict(leaf=i,part=path,point_m=[x,y,height],leaf_N=m*(v-old)/DT))
    if not desired and path in ('/Wash/Box0/Bed','/Wash/Box1/Bed'):
     self.box[i]=int(path[9])
    break
  p[:]=next_p

 def boundaries(self,i,p,v,m,rig):
  rotor=rig.xyz['rotor'];lid=rig.xyz['lid']
  d=p-rotor[0]
  if not .012<=d[2]<=.106 or abs(d[0])>.108 or abs(d[1])>.108:return
  radius=sqrt(d[0]*d[0]+d[1]*d[1])
  if radius>.108:return
  # Broad phase includes free travel, the length of the blade, tip curl
  # and wet tissue thickness. Only sample a nearby cover from below.
  reach=float(self.anatomy.length[i,0,0])+.003
  near_wall=radius+reach+np.linalg.norm(v[:2]-rotor[3][:2])*DT>=.102
  near_lid=0.<lid[0][2]-p[2]<reach+.006 and np.linalg.norm((lid[0]-p)[:2])<.125
  if not (near_wall or near_lid):return
  if bed.separated(self.anatomy,i,self,p,v,rotor,lid,DT):return
  upper,lower=blade.surfaces(self.anatomy,self,slice(i,i+1))
  points=np.concatenate((upper.reshape(-1,3),lower.reshape(-1,3)))
  for c in bed.cage(points,v,m,rotor,lid,COM,DT):
   self.stops.append(dict(c,leaf=i))
   self.hits+=.5*m*c['closing_m_s']**2

 def advance(self,t,rig):
  # Split step: solve food and its reciprocal wrench from the same state.
  # Native contacts, actual bed displacement and flow follow fetch_results.
  u=t%PERIOD;order=int(t/PERIOD)
  r,_,A,rv,w=rig.xyz['rotor']
  phi=atan2(A[1,0],A[0,0])
  self.reaction=np.zeros(3);self.moment=np.zeros(3);self.carry_mass=0.
  self.grips=[];self.rootloads=[];self.stops=[];self.rests=[];self.elastic=self.hits=0.
  for i in range(16):
   m=self.mass[i]+(self.water[i]+self.dirt[i])*.001
   p=self.root[i];v=self.vel[i];o=self.origins[i]
   desired=self.jaw_grips.get(i)
   control=np.zeros(3)
   self.box[i]=-1
   seat=float(np.linalg.norm((p-r)[:2]))<.095
   inside=seat and r[2]+.002<p[2]<r[2]+.099 and not self.joined[i]
   if desired:
    goal,theta,fold,source=desired
    control=cap(m*(1410.*(goal-p)-58.*v+np.array([0.,0.,G])),.335)
    self.grips.append([i,source,p.copy(),control.copy(),float(control@v*DT)])
    if source=='sort' and self.joined[i]:
     pull=max(0.,control[2]-m*G)
     self.attachment[i]=pull
     if pull>.074+.003*(i%4):
      self.joined[i]=False
      self.picked[i]=True
      self.elastic+=pull*.001
      self.torn+=max(0.,pull-.26)*.03
   elif inside and self.carried[i]:
    theta=atan2(p[1]-r[1],p[0]-r[0])
    fold=.31+.21*min(1.,(rig.omega/20.)**2)
   else:
    theta=self.angle[i]
    fold=self.rest[i]if self.joined[i]else .164+.038*(i%3)
   if self.joined[i]:
    self.in_basket[i]=False;self.supported[i]=True
    continue
   # Damped bending of the midrib in the material frame.
   extension=self.water[i]*.009
   self.bend[i]+=(145.*(fold-self.fold[i]-extension)-19.*self.bend[i])*DT
   self.fold[i]+=self.bend[i]*DT
   self.angle[i]+=turn(theta-self.angle[i])*min(1.,DT*34.)
   v+=control*(DT/m);v[2]-=G*DT
   self.supported[i]=self.carried[i]=False
   c=bed.solve(p,v,m,rig.xyz['rotor'],COM['rotor'],DT)
   if c is not None:
    self.hits+=.5*m*min(v[2]-rv[2]+G*DT,0.)**2
    v+=c['leaf_N']*(DT/m)
   self.boundaries(i,p,v,m,rig)
   if c is not None:
    # Integrate slip in material coordinates. Even a sticking contact
    # must travel with the solved disk during rapid acceleration.
    site=c['local_m']
    site[:2]+=(A.T@(v-c['bed_m_s']))[:2]*DT
    self.supported[i]=self.carried[i]=True
    self.carry_mass+=m
    self.reaction+=c['rotor_N'];self.moment+=c['rotor_Nm']
    self.rootloads.append(dict(c,leaf=i))
    continue
   self.landing(i,p,v,m,desired)
 def update(self,t,rig,contacts):
  u=t%PERIOD;order=int(t/PERIOD)
  r,_,A,_,_=rig.xyz['rotor']
  _,gap,dock=rig.gaps()
  # Use only native compressive pin-to-race impulses. Keep their indices
  # in this substep's raw contacts, excluding rim, stand and pivot loads.
  self.pin_contacts=[j for j,c in enumerate(contacts)
    if set(c[:2])=={'rotor','lid'} and (c[6] if c[0]=='lid' else -c[6])>0.
    and c[2+c[:2].index('lid')].startswith(PATH['lid']+'/DrivePin')
    and c[2+c[:2].index('rotor')].startswith(PATH['rotor']+'/Race')]
  self.lid_load=sum(abs(contacts[j][6]) for j in self.pin_contacts)/DT
  self.pin_gap=gap-PROJECTION
  # Close the material-coordinate contact step with the native
  # displacement. An airborne grip has no such constraint.
  for c in self.rootloads:
   i=c['leaf']
   self.root[i]=r+A@c['local_m']
   self.angle[i]+=rig.omega*DT
  local=(self.root-r)@A
  self.radial=np.linalg.norm(local[:,:2],axis=1)
  self.in_basket=(self.radial<bed.WALL)&(local[:,2]>=.015)&(local[:,2]<bed.TOP)&~self.joined
  _,q,B,_,_=rig.xyz['tap']
  angle=max(0.,2*atan2(q[1],q[3]))
  self.q=151.*min(1.,max(0.,(angle-.035)/.78))
  amount=self.q*DT
  self.rinse+=amount
  # Wash impingement and runoff. Both roots and blades share the
  # intercepted jet according to their measured distance from the tap.
  xy=self.root[:,:2]-NOZZLE[:2]
  weights=self.in_basket*np.exp(-np.sum(xy*xy,axis=1)/.0056)
  if np.linalg.norm((r-NOZZLE)[:2])>.078 or r[2]+.106>=NOZZLE[2]:weights*=0.
  incident=amount*weights/max(1.,weights.sum())
  removed=self.dirt*(1.-np.exp(-.44*incident))
  self.dirt-=removed;self.lost_grit+=float(removed.sum())
  retained=np.minimum(.43*incident,np.maximum(0.,3.65-self.water))
  self.water+=retained
  self.waste+=float(amount-retained.sum())
  self.temperatures+=(15.7-self.temperatures)*(1-np.exp(-.061*incident))+(21.4-self.temperatures)*.0018*DT
  self.cup_temp+=(15.7-self.cup_temp)*.00016*amount+(21.4-self.cup_temp)*.002*DT
  self.basin_temp+=(15.7-self.basin_temp)*.000045*amount
  acc=.073*rig.omega**2
  release=(.012+.12*max(0.,acc-4.3))*DT
  self.shed=np.maximum(0.,self.water-.105)*(1.-np.exp(-release))*self.in_basket
  self.water-=self.shed
  self.expelled=float(self.shed.sum())/DT
  if dock<.015:
   new=self.pool+self.expelled*DT
   if new>0.:self.pool_temp=float((self.pool*self.pool_temp+self.shed@self.temperatures)/new)
   self.pool=new
  else:self.waste+=float(self.shed.sum())
  for i,b in enumerate(self.box):
   if b>=0:
    dr=max(0.,self.water[i]-.23)*(1-exp(-3.*DT))
    self.water[i]-=dr;self.box_water[b]+=dr
  # Spring-return gravity outlet. The valve is held open with a
  # bounded push only when commanded, and the orifice follows its travel.
  push=self.button_force
  self.gate_speed+=DT*(push-81.*self.gate-2.8*self.gate_speed)/.044
  self.gate=float(np.clip(self.gate+DT*self.gate_speed,0.,.014))
  if self.gate in (0.,.014):self.gate_speed=0.
  self.push=push
  area=pi*.0135**2
  head=self.pool*1.e-6/(pi*.120**2)
  self.outflow=min(self.pool/DT,.67*area*sqrt(2*G*head)*1.e6*self.gate/.014)
  self.pool-=self.outflow*DT;self.drain+=self.outflow*DT
  self.pool=max(0.,self.pool)
  self.wet_edge+=(np.minimum(self.water/.8,1.)-self.wet_edge)*(1.-.76**(DT/.01))
  err=self.rinse-(self.pool+self.drain+self.waste+self.water.sum()+sum(self.box_water))
  assert abs(err)<1.e-6,err
 def values(self,rig):
  delta,gap,dock=rig.gaps()
  return dict(heads=sum(int(self.joined[j:j+8].sum()==8)for j in (0,8)),
    bed_contacts=len(self.rootloads),bed_kg=self.carry_mass,bed_N=-self.reaction[2],
    bed_xy_N=float(np.linalg.norm(self.reaction[:2])),bed_torque_Nm=self.moment[2],
    grit_g=float(self.dirt.sum()),washed_grit_g=self.lost_grit,rinse_ml=self.rinse,rpm=abs(rig.omega)*30/pi,
    a_in_basket=int(self.in_basket[:8].sum()),b_in_basket=int(self.in_basket[8:].sum()),
    basket_count=int(self.in_basket.sum()),lid_gap_mm=1000*max(abs(gap),delta),
    pin_clearance_mm=1000*(gap-PROJECTION),pin_N=self.lid_load,cover_rpm=rig.xyz['lid'][4][2]*30/pi,
    outer_pool_ml=self.pool,drained_ml=self.drain,box_a_pool_ml=self.box_water[0],box_b_pool_ml=self.box_water[1],
    order_a=int((self.box[:8]==0).sum()),order_b=int((self.box[8:]==1).sum()),
    torn_g=self.torn,retained_ml=float(self.water.sum()),waste_ml=self.waste,
    dock_error_mm=1000*dock,tap_ml_s=self.q,gate_open_mm=1000*self.gate)
