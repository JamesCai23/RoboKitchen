import sys,os,time,json,math,argparse,ctypes as ct
from pathlib import Path
import numpy as np
from .amount import masses,keys
from math import pi,sin,cos,sqrt,hypot
C=ct.c_double
LIP_X=np.linspace(-.97,.97,32)
LIP_W=np.sqrt(1-LIP_X*LIP_X)
def addr(x):return ct.c_void_p(x.ctypes.data)
def dumps(x):return json.dumps(x,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item(),allow_nan=False)
def write(f,x):Path(f).write_text(dumps(x))
lib=ct.CDLL(str(Path(__file__).with_name('bed.so')))
names='pan pot water gravy oilmass solids tpan tpot watt boiler lid evap steam sw sp covered hiss bubble heat1 heat2 waterT sauceT meatloss absorbed caramel juice starch glass rim knob'.split()
class Heat(ct.Structure):_fields_=[(k,C) for k in names]
def vec(*a):return np.array(a,float)
def rot(q):
 c,s=cos(q),sin(q)
 return np.array([[c,0,s],[0,1,0],[-s,0,c]])
# base centres in W, z = inside floor. Nominal load cell displacement is read back separately.
sites=[
('sear',.085,-1.392,1.007,.155,.099,1.19),('roots',.64,-1.394,1.007,.122,.136,1.24),
('dish1',.950,-1.262,.945,.111,.038,.51),('dish2',1.194,-1.262,.945,.111,.038,.48),
('dish3',.950,-1.562,.945,.111,.038,.53),('dish4',1.194,-1.562,.945,.111,.038,.52),
('first',-.324,-1.215,.942,.077,.048,.2),('second',-.507,-1.215,.942,.077,.048,.2),('third',-.33,-1.416,.942,.077,.048,.2),
('reserve',-.50,-1.47,.942,.086,.079,.3),('board',-.457,-1.733,.954,.133,.03,.43),
('onion',-.797,-1.365,.964,.093,.066,.26),('batons',-.815,-1.59,.964,.097,.071,.26),
('swede',.503,-1.99,.945,.103,.083,.38),('potato',.773,-1.99,.945,.108,.085,.41),
('greens',1.19,-1.923,.944,.128,.046,.39),('bay',-.751,-1.794,.963,.051,.024,.1),
('garlic',-.89,-1.805,.963,.039,.038,.09),('thyme',-.758,-1.939,.963,.037,.033,.08),
('oil',-.276,-1.922,.943,.036,.036,.08),('paste',-.406,-1.95,.943,.044,.045,.1),
('jug',-.564,-1.951,.942,.056,.119,.22),('pepper',.924,-1.884,.943,.032,.03,.08),
('ladle',.212,-2.015,.944,.065,.022,.24),('lid',-.10,-1.993,.938,.16,.009,.52),
('tong',-.87,-1.937,1.115,.015,.02,.18),('spoon',-.25,-1.643,1.118,.019,.02,.13),
('press',.37,-1.534,1.108,.077,.02,.49),('blade',-.457,-1.733,1.066,.122,.01,.41),
('drainer',.64,-1.394,1.009,.119,.13,.22)]
LAD,LID,TONG,SPOON,PRESS,KNIFE,DRAIN=range(23,30)
HOME=np.array([row[1:4] for row in sites])
TARE=np.array([row[-1] for row in sites])
def initial():
 rng=np.random.default_rng(1635)
 p=[];ids=[]
 def add(k,j,i,m,x,y,z,r,l=0,angle=0,bond=0,parent=None):
  row=np.zeros(32);row[:4]=j,x,y,z
  row[7:17]=r,l,angle,m,k,m,21,21,21,m*[.71,.91,.88,.88,.90,.79,.89,.48,.65,.6][k]
  row[26:29]=bond,r,l
  p.append(row);ids.append([keys[k],i,parent])
 for k in range(10):
  for i,m in enumerate(masses[k]):
   if k==1:
    x,y=(i%4-1.5)*.053,(i//4-1)*.054
    R=.0231*(m/26.7)**(1/3)
    for q in range(4):
     a=(q+.5)*pi/2
     add(k,10,i*4+q,m/4,x+.58*R*cos(a),y+.58*R*sin(a),.78*R,.493*R,0,a,1,i)
    continue
   j=[6+i//8,10,11,12,13,14,15,16,17,18][k]
   for sub in range(4 if k==2 else 1):
    w=m/(4 if k==2 else 1)
    r=(.75*w/(1e6*pi*[1.04,1,.96,1,1.04,1.07,.78,.23,1,.22][k]))**(1/3)
    l=0;a=rng.uniform(0,6.283)
    if k in (3,6,7):
     l=[.0255,.048,.021][(3,6,7).index(k)]*rng.uniform(.87,1.1)
     r=sqrt(w/(1e6*pi*(2*l+.013)*(.62 if k==6 else .96)))
     a=(pi*.5 if k==6 else 0)+rng.uniform(-.18,.18)
    if k==9:r=.0069
    u=len(p);R=sites[j][4]-r-l
    for attempt in range(2500):
     x,y=rng.uniform(-R,R,2)
     if hypot(x,y)>R:continue
     if k in (3,6):x,y=(.0,(i%5-2)*.024) if k==3 else ((i%5-2)*.026,0.)
     z=r
     for prev in p:
      if prev[0]!=j:continue
      d=hypot(x-prev[1],y-prev[2])
      if d<r+prev[7]+.001:z=max(z,prev[3]+r+prev[7]+.001)
     if z+r<=sites[j][5]+.009 or attempt==2499 or k in (3,6):break
    add(k,j,u,w,x,y,z,r,l,a,parent=i)
 return np.array(p),ids
class World:
 def __init__(self,args,case,live):
  self.args=args;self.case=case;self.live=live
  self.root=Path(args.out)/case;self.root.mkdir(parents=True,exist_ok=True)
  self.log=(self.root/'events.jsonl').open('w')
  self.start=time.monotonic();self.tick=0;self.sec=0;self.label='reset';self.target=0
  self.p,self.ids=initial();self.kind=self.p[:,11].astype(int)
  self.b=np.zeros((len(sites),15));self.b[:,:5]=[row[1:6] for row in sites]
  self.t=Heat(pan=21,pot=21,water=2200,waterT=21,sauceT=21,tpan=21,tpot=21,glass=21,rim=21,knob=21)
  self.liq=np.zeros((len(sites),5));self.liq[19:23,:4]=np.diag([27.6,64.8,606,.5])
  self.drops=[];self.film=np.zeros((len(sites),5));self.air=np.zeros(5);self.drain=0
  self.temp=np.ones(len(sites))*21;self.hold=None;self.drive=None;self.event=None
  self.strain=0;self.jaw=.045;self.dz=np.zeros(len(sites));self.loads=np.zeros(len(sites))
  self.tool=0;self.blade=np.zeros(8);self.lip=-1;self.mark='';self.duty=0;self.view='room'
  self.peaks=np.zeros(6);self.applied=np.zeros(5);self.contact=0;self.pouring=False
  self.work=0;self.moved=0;self.heat_map=[];self.basket=0;self.release=False
  self.w0=self.p[:,10].sum()+self.liq.sum()+2200
  self.rim_impulse=0;self.onset=0;self.twist=0.;self.twist_rate=0.;self.sound=np.zeros(6);self.waiting=False
  from .cutter import Cutter
  self.knife=Cutter(self);self.contacts=(self.root/'contacts.jsonl').open('w')
  from . import ladle
  self.ladle=ladle;ladle.init(self)
  self.seq=0;self.mstart=time.monotonic();self.windows=[];self.maker=None
  self.traj=[];self.probes=[];self.scale=None
  for i in range(210): self.contact_step(.004,0)
  self.p[:,4:7]=0;self.b[:,10:]=0
  self.weight();self.initial=self.loads.copy()
  write(self.root/'reset.json',dict(parts=self.ids,bodies=self.p,sites=sites,loads=self.loads,lots=self.liq))
 def trace(self,event,**fields):
  self.contacts.write(dumps(dict(tick=self.tick+1,event=event,**fields))+'\n')
 def inside(self,j,k=None):
  a=self.p[:,0]==j
  if k is not None:a&=self.kind==k
  return np.flatnonzero(a)
 def mass(self,j,k=None):return self.p[self.inside(j,k),10].sum()
 def weight(self):
  ix=self.p[:,0].astype(int);ix[ix==-2]=TONG
  self.grams=np.bincount(ix[ix>=0],weights=self.p[ix>=0,10],minlength=len(self.b))+self.liq.sum(1)+self.film.sum(1)
  t=self.t;self.grams[0]+=t.oilmass+t.gravy;self.grams[1]+=t.water
  if self.drive==DRAIN:
   lifted=self.mass(1)
   self.grams[1]-=lifted;self.grams[DRAIN]+=lifted
  else:self.grams[1]+=TARE[DRAIN]*1000
  if t.lid:self.grams[0]+=TARE[LID]*1000
  self.loads=(TARE+self.grams*.001)*9.81
  if self.drive is not None:self.loads[self.drive]=0
  if t.lid:self.loads[LID]=0
  self.loads[0]+=self.rim_impulse*20
  if self.tool:self.loads[int(self.blade[0])]+=self.contact
  return self.loads
 def residual(self):
  t=self.t
  return self.w0-(self.p[:,10].sum()+self.liq.sum()+self.film.sum()+self.air.sum()+self.drain+t.oilmass+t.water+t.gravy+t.evap+t.steam)
 def info(self):
  t=self.t;p=self.p;beef=p[self.kind==0];fungus=p[self.kind==1];roots=p[np.isin(self.kind,[4,5])]
  return dict(action=self.label,tick=self.tick,material_s=self.sec,elapsed_s=time.monotonic()-self.start,
   pan_C=t.pan,water_C=t.waterT,gravy_C=t.sauceT,swede_s=t.sw,potato_s=t.sp,simmer_s=t.covered,
   pan_g=self.mass(0),root_g=self.mass(1),water_g=t.water,sauce_g=t.gravy,solid_g=t.solids,
   solids_fraction=t.solids/t.gravy if t.gravy>0 else None,pan_evap_g=t.evap,pot_steam_g=t.steam,
   pan_input_J=t.heat1,pan_set_C=t.tpan,pan_limit_W=t.watt,beef_juice_g=t.meatloss,fungi_uptake_g=t.absorbed,
   adhered_gravy_g=p[:,31].sum(),bowl_coat_g=[p[self.inside(j),31].sum() for j in range(2,6)],
   lid_C=[t.glass,t.rim,t.knob],min_both_faces=beef[:,17:19].min(),turns=beef[:,25]/pi,
   onion_soft=p[self.kind==2,19],onion_core=p[self.kind==2,14],
   min_sear=np.max(beef[:,17:19],1).min(),min_core_C=beef[:,14].min(),min_soft=beef[:,19].min(),
   fungi=[fungus[:,22].sum(),fungus[:,23].sum()],min_root_soft=roots[:,19].min(),mash=np.average(roots[:,20],weights=roots[:,10]),
   drain_g=self.drain,evap_g=t.evap+t.steam,plates_g=self.grams[2:6],loads_N=self.loads[:6],
   peak=self.peaks,residual_g=self.residual(),work_J=self.work)
 def note(self,label):
  self.label=label;self.weight()
  rec=self.info()
  assert abs(rec['residual_g'])<1e-4,rec
  print(label,self.tick,*(round(rec[x],2) for x in ['material_s','pan_C','water_C','gravy_C','pan_g','root_g','min_sear','swede_s','potato_s','simmer_s','sauce_g','mash']),flush=True)
  self.log.write(dumps(rec)+'\n');self.log.flush()
  self.probes.append((self.tick,self.sec,self.p.copy(),self.b.copy(),self.loads.copy()))
 def contact_step(self,h,recv):
  fail=lib.grains(addr(self.p),len(self.p),addr(self.b),len(self.b),C(h),recv,self.tool,addr(self.blade),addr(self.sweep),addr(self.hits))
  if fail:raise RuntimeError(('spill',self.label,fail-1,self.p[fail-1,:12],self.b[recv,:6],self.b[self.drive,:10] if self.drive is not None else None))
 def height(self,j):
  ix=self.inside(j)
  return float((self.p[ix,3]+self.p[ix,7]).max(initial=0))
 def fluidlevel(self,j):
  t=self.t
  vol=(t.water if j==1 else t.gravy+t.oilmass if j==0 else self.liq[j].sum()+self.film[j].sum())*1e-6
  if vol<=0:return 0.
  if j==LAD:
   lo,hi=-.12,self.b[j,4]
   if self.b[j,5]>=pi/2:return 0.
   for _ in range(14):
    mid=(lo+hi)*.5
    if self.ladle.volume(self.b[j],mid)>vol*1e6:hi=mid
    else:lo=mid
   return hi
  area=pi*self.b[j,3]**2;h=vol/area
  ix=self.inside(j)
  m=self.p[ix,10];z=self.p[ix,3];r=self.p[ix,7];diameter=2*r
  for i in range(6):
   h=(vol+1e-6*(m*np.clip((h-z+r)/diameter,0,1)).sum())/area
  return h
 def emit(self,j,dst,h):
  t=self.t;b=self.b[j];a=b[5];q=self.liq[j];mass=q.sum()
  if mass<.0001 or a<.02:return
  r,H=b[3:5]
  # head over the lower lip of a tilted vessel
  if j==LAD:retention=self.ladle.retention(b)
  elif a<pi/2:
   x,y=LIP_X,LIP_W
   retention=pi*r*r*1e6*np.average(np.maximum(0,H-(1-x)*r*math.tan(a)),weights=y)
  else:retention=0
  dm=min(mass,max(0,mass-retention),h*(95 if j in (19,20) else 7 if j==22 else 390))
  if dm<=0:return
  dm=dm*q/mass;q-=dm
  pos=b[:3]+rot(a)@vec(r,0,H)
  self.air+=dm
  self.drops.append([pos,vec(.11*cos(a),.018*sin(240*self.sec),-.19),dm,self.temp[j],dst])
 def fall(self,h):
  # The bed is fixed between grains() calls. Reuse the displacement
  # solution only until an impact changes the receiving volume.
  t=self.t;keep=[];heights={}
  # Independent free flights in a single array. Keep impact resolution
  # in emission order, including level invalidation after each impact.
  flight=np.array([(drop[0],drop[1]) for drop in self.drops])
  flight[:,1,2]-=9.81*h
  flight[:,0]+=flight[:,1]*h
  for i,(_,_,m,tmp,d) in enumerate(self.drops):
   pos,v=flight[i,0],flight[i,1]
   b=self.b[d]
   if d not in heights:
    heights[d]=b[2]+(min(.048,self.height(d)) if d>=2 else self.fluidlevel(d))
   if pos[2]>heights[d]:keep.append([pos,v,m,tmp,d]);continue
   del heights[d]
   r=hypot(*(pos[:2]-b[:2]))
   if r>b[3]:raise RuntimeError(('drip outside',self.label,r,pos))
   self.air-=m;self.sound[3]+=m.sum()*abs(v[2])
   if d==0:
    t.oilmass+=m[0];g=m.sum()-m[0]
    if g>0:
     t.sauceT=(t.sauceT*t.gravy+tmp*g)/(t.gravy+g)
     t.gravy+=g;t.solids+=m[1]*.31+m[2]*.046
   else:
    if m[4]>0:self.sauced[d]+=m[4]*np.r_[1.,pos[:2]-b[:2]]
    old=self.liq[d].sum();self.temp[d]=(old*self.temp[d]+m.sum()*tmp)/(old+m.sum());self.liq[d]+=m
  self.drops=keep
 def spot(self,tag,view,n=6):
  if self.duty:raise RuntimeError(('clip overlap',self.mark,tag,self.duty))
  self.mark=tag;self.duty=n;self.view=view
 def tick_once(self,goal=None):
  if self.live:self.live.before(self)
  h=.05/12;self.b[:,10:]=0;self.sound[:]=0;self.contact=0;self.applied[:]=0
  self.hits[:]=0.
  j=self.drive;t=self.t;self.rim_impulse=0.;self.onset=0
  if goal is not None:
   b=self.b[j];mass=TARE[j]+.001*self.grams[j];I=mass*(.003+b[3]**2*.47)
  for q in range(12):
   f=0
   if goal is not None:
    b=self.b[j]
    if q%3==0:mass=TARE[j]+.001*self.grams[j]
    u=b[6:9];x=b[:3];theta=b[5];om=b[9]
    acc=(goal[:3]-x)*950.-57*u
    ln=sqrt(acc@acc)
    if ln>16:acc*=16/ln
    f=mass*(acc+vec(0,0,9.81))
    torque=np.clip(I*(740*(goal[3]-theta)-52*om),-1.9,1.9)
    if self.tool==3:
     reaction=self.knife.step(self,q,h)
     # Compensate measured resistance with a limited downward drive.
     f[2]-=min(28.,reaction)
     acc[2]-=max(0.,reaction-28.)/mass
     self.contact=max(self.contact,reaction)
    if self.tool in (1,2):
     self.blade[1:4]=x-self.b[int(self.blade[0]),:3];self.blade[6:]=u[:2];self.blade[5]=0
    fn=sqrt(f@f)
    if fn>65:f*=65/fn;acc=f/mass-vec(0,0,9.81)
    u+=acc*h;om+=h*torque/I
    x+=u*h;b[9]=om;b[5]+=h*om
    if j==KNIFE and x[2]<=self.b[10,2]+.00001:
     x[2]=self.b[10,2];u[2]=max(0.,u[2])
    if j==LID:
     seat=self.b[0,2]+self.b[0,4]+.0004
     if np.linalg.norm(x[:2]-self.b[0,:2])<.002 and x[2]<=seat:
      impulse=mass*max(0.,-u[2])
      if not t.lid:
       self.rim_impulse=impulse;self.onset=q*200
       self.trace('seat',substep=q,speed=-u[2],impulse_Ns=impulse,lid_C=t.glass,sauce_C=t.sauceT)
      self.contact=max(self.contact,impulse/h)
      x[2]=seat;u[2]=max(0.,u[2]);t.lid=1
     elif x[2]>seat+.00005:t.lid=0
    self.applied[:3]+=f/12;self.applied[3]+=torque/12
    self.peaks[0]=max(self.peaks[0],min(fn,65));self.peaks[1]=max(self.peaks[1],abs(torque))
    self.work+=abs(f@u+om*torque)*h
    if self.pouring:self.emit(j,self.target,h)
    if self.hold is not None:
     a=self.p[self.hold]
     force=a[10]*.001*sqrt((acc@acc)+96.24+19.62*acc[2])
     if force>self.jaw_force*.7:raise RuntimeError('lost pinch')
     self.peaks[2]=max(force,self.peaks[2])
     a[1:4]=x;a[4:7]=u
     if self.twist:
      # Opposed rolling pads pinch across x. Torque acts about the pinch axis.
      inertia=.42*.001*a[10]*a[7]**2
      cap=min(.003,.48*self.jaw_force*.006)
      tau=np.clip(inertia*(345*(self.twist-a[25])-34*self.twist_rate),-cap,cap)
      self.twist_rate+=tau*h/inertia
      a[25]+=self.twist_rate*h
      self.applied[4]+=tau/12;self.work+=abs(tau*self.twist_rate)*h
      self.contact=self.jaw_force
   if j==LAD:
    err=(self.az_goal-self.sweep[1]+pi)%(2*pi)-pi
    self.az_speed+=h*np.clip(315*err-31*self.az_speed,-27,27)
    self.sweep[1]+=self.az_speed*h
   if self.sweep[0]>=0:
    # Enforce the source floor against the skirt and the flat of the tool.
    sn,cs=sin(b[5]),cos(b[5])
    floor=self.b[int(self.sweep[0]),2]+max(b[3]*sn-b[4]*cs,.029*sn)+.0006
    if b[2]<floor:
     b[2]=floor;b[8]=max(0.,b[8])
    if self.sweep[0]==0:self.ladle.flux(self,h)
   self.contact_step(h,self.target)
   if self.drops:self.fall(h)
   if self.tool in (1,2):
    F=min(53,self.blade[5]);self.contact+=F/12
    if self.tool==2:
     b[8]+=F*h/(mass+1.35)
     if b[2]<self.b[1,2]+.001:b[2]=self.b[1,2]+.001;b[8]=max(0.,b[8])
   if self.basket>0 and t.water>0:
    # perforated insert above the free surface, hydraulic discharge to waste
    dh=max(0,self.b[DRAIN,2]-self.b[1,2])
    dm=min(t.water,1000*sqrt(2*9.81*dh)*.54*h)
    t.water-=dm;self.drain+=dm;self.sound[3]+=dm
  self.peaks[3]=max(self.peaks[3],self.contact)
  self.sound[0]=self.b[:,11].sum()+self.rim_impulse
  self.sound[1]=self.b[:,12].sum()+self.contact*(0 if j is None else abs(self.b[j,8]))*.05
  if self.hold is None and self.tool==0 and self.drive is None:self.applied[:]=0
  lib.cook(addr(self.p),len(self.p),ct.byref(t),1,C(.05))
  self.sound[4:]=t.hiss,t.bubble
  self.temp[:2]=[t.pan,t.pot];self.temp[2:6]+=(21-self.temp[2:6])*.05*.0015
  self.sec+=.05
  self.weight()
  self.ladle.sample(self)
  self.tick+=1
  if self.live:self.live.step(self)
  if self.duty:self.duty-=1
  if self.tick:
   self.traj.append([self.tick,self.sec,time.monotonic()-self.start,j if j is not None else -1,*self.applied,*self.loads[:6],self.contact,*self.sound,t.pan,t.waterT,t.gravy,t.sauceT,t.sw,t.sp,t.covered,t.evap,t.steam,self.residual(),t.glass,t.rim,t.knob,self.rim_impulse,self.onset,t.lid])
