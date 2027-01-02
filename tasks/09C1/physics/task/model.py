from math import sin,cos,sqrt,pi,exp,hypot
import numpy as np, json, ctypes as ct, os, subprocess, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
names='olive_oil onion salt garlic_clove risotto_rice cherry_tomatoes vegetable_stock parmesan mascarpone basil black_pepper'.split()
O,I,S,G,R,T,V,P,M,B,X=range(11)
W,C,A,J,D,E,F,L,Q,H,Y,Z=range(11,23)
cp=np.array([2,3.7,.9,3.4,1.55,3.92,4.18,2.5,3.1,3.7,1])
mass=np.array([27.3,110,.5,5,175,400,600,20,30,10,.25])
density=np.array([.91,.66,1.3,.68,.8,1,1,.58,.98,.24,.65])
# Local support coordinates in kitchen_09
origin=np.array([-.84,-1.872,.933])
sites=np.array([[0.,0.,.036],[.443,-.149,0],[.443,.133,0],[.221,-.082,0]])
tares=np.array([1.46,.44,.44,.29])
floors=np.array([.009,.009,.009,.005])
widths=np.array([.0119,.0104,.0104])
idx=np.arange(441); XY=np.stack([idx%21-10,idx//21-10],1)
inside=np.sum(XY**2,1)<=100
def blank():return np.zeros(23)
def lot(i,m,t):
 a=blank();a[i]=m;a[Q]=m*cp[i]*t
 if i==T:a[H]=m*t
 return a
def grams(a):return a[:11].sum()
def temp(a):return a[Q]/(a[:11]@cp) if grams(a)>1e-9 else 22.
def jsonable(v):return v.tolist() if isinstance(v,np.ndarray) else v.item()
def put(f,v):Path(f).write_text(json.dumps(v,default=jsonable,indent=1,allow_nan=False))
def allocate():
 q=json.load(open(ROOT.parent/'contract.json'))['quantities']
 lots={}
 for i,n in enumerate(names):
  w=[mass[i]] if i!=V else [300.,300.]
  why={O:'2 x 15 ml, density 0.91 g/ml',I:'one trimmed raw onion, diced as filmed, 110 g model weight',G:'one minced raw clove, estimated 5 g',V:'two 300 ml allocations, 1 g/ml model density',T:'400 g canned lot incl packing juice'}.get(i,'net metered by ingredient mass')
  lots[n]=dict(unit=q[n]['unit'],issued=q[n]['quantity'],body_masses_g=w,total_g=sum(w),asset='task/model.py: '+n,resolution=why)
 put(ROOT/'payload/amounts.json',dict(id='09C1',lots=lots))

def kernel():
 out=ROOT/'repair85/bed.so'; src=Path(__file__).with_name('bed.cpp')
 if not out.exists() or out.stat().st_mtime<max(src.stat().st_mtime,src.with_name("markers.hpp").stat().st_mtime):
  subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(src),'-o',str(out)],env={**os.environ,'TMPDIR':str(out.parent)},check=True)
 fn=ct.CDLL(str(out)).evolve
 fn.argtypes=[ct.c_void_p]*4+[ct.c_int]+[ct.c_double]*9+[ct.c_void_p]; fn.restype=None
 return fn

def clamp(x,lo=0,hi=1):return max(lo,min(hi,x))
def rotate(a):return np.array([[cos(a),0,sin(a)],[0,1.,0],[-sin(a),0,cos(a)]])
def volume(r,b,h):return pi*h*(r*r+r*b+b*b)/3*1e6
# Well and immersed shell. Axial coordinates start at the wet floor and
# at the ladle's lowest exterior point respectively. SI dimensions.
seat_h=.002
def section(z,b,r,h):
 return b+(r-b)*clamp((z-seat_h)/h)
def capacity_to(z,b,r,h):
 z=max(0.,z)
 return (pi*1.e6*(b*b*min(seat_h,z)+r*r*max(0.,z-seat_h-h))
         +volume(section(z,b,r,h),b,clamp(z-seat_h,0.,h)))
class Well:
 def __init__(self,a):
  u=a.tools['ladle']
  self.outer=(.0335,.0455,u.h)
  self.shell=(u.b+.001,u.r+.001,u.h)
  self.floor=a.floor(3)
  self.bottom=u.q[2]-seat_h-self.floor
  self.lip=self.bottom+seat_h+u.h
  self.aligned=(np.linalg.norm(u.q[:2]-a.support[3,:2])<.00046 and abs(u.q[3])<.002)
  self.stock=a.well[V]
 def displaced(self,z):
  return capacity_to(min(z,self.lip)-self.bottom,*self.shell) if self.aligned else 0.
 def free(self,z):
  return capacity_to(z,*self.outer)-self.displaced(z)
 def depth(self):
  lo,hi=0.,.080
  for _ in range(32):
   mid=.5*(lo+hi)
   if self.free(mid)<self.stock:lo=mid
   else:hi=mid
  return (lo+hi)*.5
 def sample(self):
  depth=self.depth()
  return dict(stock_ml=self.stock,depth_m=depth,lip_m=self.lip,aligned=bool(self.aligned),
              displaced_ml=self.displaced(depth),free_ml=self.free(depth),head_m=depth-self.lip)
def rim_z(t,r,b,h):return min(-abs(sin(t))*b,h*cos(t)-abs(sin(t))*r)
class Tool:
 def __init__(self,key,x,y,r,h,i=None,b=None,tare=.116):
  self.key=key; self.r=r; self.b=b or r*.85;self.h=h;self.tare=tare
  self.home=np.array([x,y,.004 if key!='wood' else .001,0.])
  self.q=self.home.copy();self.v=np.zeros(4);self.goal=None;self.force=np.zeros(4);self.w=0.; self.peak=np.zeros(2)
  self.a=blank() if i is None else lot(i,300. if i==V else mass[i],81 if i==V else 8 if i==M else 22)
  self.i=i;self.flow=0.;self.travel=0.;self.stand=0.;self.wear=0.;self.rasp_v=0.
  self.cap=volume(r,self.b,h)
  # Constant integration radii of this frustum, including every slice.
  self.slice_z=(np.arange(24)+.5)*self.h/24
  self.slice_r=self.b+(self.r-self.b)*self.slice_z/self.h
  assert i is None or i==P or grams(self.a)/density[i]<self.cap,(key,self.cap,grams(self.a)/density[i])
 @property
 def load(self):return self.tare+grams(self.a)*.001
 @property
 def rho(self):return density[self.i] if self.i!=None else (1. if self.a[V]>.96*grams(self.a) else .99)
 def pose(self,x,y,z,a=0):self.goal=np.array([x,y,z,a],float)
 def drive(self,h,drag,base):
  a=self.q[3];m=self.load
  # External four-DOF clamp with opposed pads, centre force and wrist couple.
  inertia=m*(.002+.23*self.r**2+.29*self.h**2)
  f=np.zeros(4)
  if self.goal is not None:
   f=(self.goal-self.q)*2600-self.v*94
   f[:3]*=m;f[2]+=9.81*m;f[3]*=inertia
   f[:3]*=min(1.,16/(1e-12+sqrt(f[:3]@f[:3])));f[3]=clamp(f[3],-.68,.68)
   self.peak=np.maximum(self.peak,[sqrt(f[:3]@f[:3]),abs(f[3])])
  self.force=f;self.v[:3]+=(f[:3]-drag)*(h/m);self.v[2]-=9.81*h
  self.v[3]+=h*f[3]/inertia
  self.q+=self.v*h;self.w+=h*(self.v@f)
  self.stand=0.
  # Unilateral compliant bottom stop. Floating tilt accommodated by lowest rim.
  z=base-rim_z(self.q[3],self.r,self.b,self.h)+(.001 if self.key=='wood' else .002 if self.key in ('ladle','scoop') else .004)
  if self.q[2]<z:
   self.stand=max(0.,-self.v[2]*m/h)
   self.q[2]=z;self.v[2]=max(self.v[2],0.)
   if self.goal is None:
    self.v[:2]*=exp(-300*h);self.v[3]*=exp(-160*h)
 def lip(self):
  return self.q[:3]+rotate(self.q[3])@np.array([self.r,0,self.h])
 def retained(self):
  # Tilted frustum. Integrate submerged circular segments to the low lip.
  a=max(0.,self.q[3]);phi=0. if self.rho==1. or self.i==O else .21 if self.i==T else .48
  t=max(0.,a-phi)
  if t<1e-5:return self.cap
  if t>pi*.5:return 0.
  z=self.slice_z;r=self.slice_r
  u=np.clip((self.r-(self.h-z)*cos(t)/sin(t))/r,-1,1)
  return (r*r*(np.arccos(u)-u*np.sqrt(1-u*u))).sum()*self.h/24*1e6
class Model:
 def __init__(self):
  self.evolve=kernel()
  lib=ct.CDLL(str(ROOT/'repair85/bed.so'))
  self.stir_step=lib.stir_step
  self.stir_step.argtypes=[ct.c_void_p]*9+[ct.c_double]*8
  self.stir_step.restype=None
  self.deposit=lib.deposit
  self.deposit.argtypes=[ct.c_void_p]*2+[ct.c_double]*4
  self.deposit.restype=ct.c_int
  self.advect=lib.advect
  self.advect.argtypes=[ct.c_void_p,ct.c_int,ct.c_double]+[ct.c_void_p]*4+[ct.c_double,ct.c_void_p]
  self.advect.restype=ct.c_double
  self.parcels=np.empty(128,np.uintp);self.hits=np.empty(129,np.int32)
  self.tracers=np.zeros((3,2+6144*6))
  self.source={};self.serial=0;self.cohesion_ns=0.
  # x,y of openings, inner rim radius and cavity depth
  self.tools={a[0]:Tool(*a) for a in [
    ('oil',-.253,-.328,.031,.026,O),('onion',-.249,-.211,.052,.032,I),
    ('salt',-.181,-.36,.021,.015,S),('garlic',-.112,-.342,.024,.02,G),
    ('rice',-.25,-.072,.052,.036,R),('tomato',-.249,.079,.06,.048,T),
    ('jug',-.25,.229,.045,.066,V,.039,.192),('wood',-.239,.358,.019,.055,None,.013,.074),
    ('rasp',.113,.319,.041,.021,P,.034,.193),('cream',.217,.291,.031,.023,M),
    ('basil',.328,.341,.038,.026,B),('pepper',.187,.377,.02,.014,X),
    ('ladle',-.09,.235,.044,.0219,None,.032,.102),
    ('scoop',.008,.228,.052,.029,None,.035,.135)]}
  self.tools['ladle'].home[2]=self.tools['scoop'].home[2]=.002
  for u in self.tools.values():u.q=u.home.copy()
  self.well=lot(V,300,81)
  self.g=np.zeros((3,441,23));self.d=np.zeros((3,441,6));self.vap=np.zeros(11)
  self.plate=np.zeros((3,5));self.plate[:,0]=22.
  self.support=sites.copy();self.air=[];self.waste=blank()
  self.angle=0.;self.t=self.therm=0.;self.tick=0;self.target=self.power=0.;self.impact=self.rub=self.press=self.shear=self.scrape=0.
  self.imp=np.zeros(4);self.drag=np.zeros(3);self.peak_load=np.zeros(4);self.mins=np.full(4,99.)
  self.flow=0.;self.moved=0.;self.picks=[];self.stock=[];self.max_error=0.;self.early=None;self.depth=0.
  self.rng=np.random.default_rng(901);self.fx=0.;self.released=0;self.forcepeak=0.;self.counter_gap=10.
  self.trace=[];self.centre=np.zeros(3)
  self.dips=[];self.peak_bowl=np.zeros(2)
 def totals(self):
  return self.g.sum(1)
 def balance(self):
  a=self.totals().sum(0)+self.well+self.waste
  for u in self.tools.values():a+=u.a
  for drop in self.air:a+=drop[2]
  return a[:11]+self.vap-mass
 def m(self):
  a=self.g[0].sum(0);m=grams(a);d=self.d[0]
  return dict(g=m,T=temp(a),plate=self.plate[0,0],rice=a[R],stock=a[V],free=d[:,5].sum(),water=a[W],core=a[C]/max(.01,a[R]),gel=a[J]/max(.01,a[R]),coat=a[A]/max(.01,a[R]),starch=a[D],emulsion=a[E]/max(.01,a[P]+a[M]),onion=a[Y]/max(.01,a[I]),garlic=a[Z]/max(.01,a[G]),split=a[L]/max(.01,a[T]),tom_core=a[H]/max(.01,a[T]),soft=a[F]/max(.01,a[T]),vapour=self.vap.sum(),pressure=d[:,1].max(),peak_depth=d[:,0].max(),well=self.well[V])
 def snapshot(self):
  return dict(tick=self.tick,t=self.t,material_s=self.therm,pot=self.m(),beds=self.totals(),vapour=self.vap.copy(),well=self.well.copy(),loss=self.waste.copy(),reserves={k:u.a[:11].copy() for k,u in self.tools.items()},loads=self.loads(),error=self.balance(),air_g=sum(grams(d[2])for d in self.air))
 def floor(self,j):return self.support[j,2]+floors[j]
 def loads(self):
  return np.r_[self.totals()[:,:11].sum(1),self.well[V] if "reserve" not in self.tools else 0.]*.00981+self.imp+[self.press,0.,0.,0.]
 def inlet(self,j,p,a,speed):
  # Impact jet spreads over a finite footprint; deposition conserves all fields.
  # The radial impact sheet travels for about 30 ms before the
  # neighbouring columns take over. Its reach scales with incident speed.
  radius=.025+.030*clamp(speed,0.,1.35) if j else .042
  first=(j==0 and a[P]+a[M]>0 and self.early is None)
  if first:pre=self.m()
  assert a.flags.c_contiguous and self.g.flags.c_contiguous and a.dtype==self.g.dtype==np.float64
  if not self.deposit(self.g[j].ctypes.data,a.ctypes.data,p[0]-self.support[j,0],p[1]-self.support[j,1],widths[j],radius):
   self.waste+=a;return
  if first:self.early=pre
  m=grams(a);k=m*.001*speed;self.imp[j]+=k/.05;self.impact+=k;self.fx=p[0];self.moved+=m
 def drop(self,u,a,dt):
  v=grams(a)
  if v<1e-12:return
  p=u.lip();vel=np.array([.038,0.,-.10])
  if u.i==P:
   p=u.q[:3]+[u.travel,self.rng.uniform(-.018,.018),-.002]
  else:
   p[1]+=self.rng.uniform(-.007,.007)
   vel[0]+=self.rng.uniform(-.04,.04)
  # A continuous stock jet leaves one narrow, moving low point.
  # Retain the measured flux, parcel mass, gravity and actual flight time.
  if a[V]>.999*v:
   p[1]=u.lip()[1]+.00047*sin(41*self.serial/240.)
   vel[0]=.038+.006*sin(37*self.serial/240.)
   vel[2]=-max(.10,.63*sqrt(19.62*(v/dt/(.70*2*u.r*sqrt(19.62)*1e6))**(2/3)))
  elif u.key=='scoop' and a[R]>0:
   # The sticky, mixed discharge shares the low point. Use the hydraulic
   # head of the existing weir flux for the exit speed relative to the
   # descending rim. Do not change the retained volume or discharge mass.
   wet=clamp((a[E]+2*a[D])/(v*.088))
   p[1]+=(u.q[1]-p[1])*.74*wet
   head=(v/dt/(.70*2*u.r*sqrt(19.62)*1.e6*u.rho))**(2/3)
   rim_v=u.v[2]-u.v[3]*(p[0]-u.q[0])
   vel[2]=min(0.,rim_v)-max(.10,.73*sqrt(19.62*head))
  self.source[id(a)]=(u.key,self.serial)
  self.launch(p,vel,a,self.rng.uniform(0,2*pi))
  self.flow+=v/.05;u.flow+=v/.05;self.fx=p[0]
 def launch(self,p,v,lot,seed):
  # Both slices own the same backing array until the parcel lands.
  # The pointer list follows the emission order, including two stock lips.
  key,step=self.source[id(lot)]
  row=np.empty(10);row[:3]=p;row[3:6]=v
  row[6]=step if key=='scoop' else -1
  row[7:]=grams(lot),lot[E],lot[D]
  n=len(self.air)
  if n==len(self.parcels):
   self.parcels=np.resize(self.parcels,n*2);self.hits=np.empty(n*2+1,np.int32)
  self.parcels[n]=row.ctypes.data
  self.air.append((row[:3],row[3:6],lot,seed))
 def transport(self,dt):
  if not self.air:return
  assert self.support.flags.c_contiguous
  self.cohesion_ns=self.advect(self.parcels.ctypes.data,len(self.air),dt,self.support.ctypes.data,
       self.d.ctypes.data,widths.ctypes.data,floors.ctypes.data,self.cohesion_ns,self.hits.ctypes.data)
  # Only landing parcels cross the Python boundary. Deposit in exactly
  # the original order, before the tools emit on this same substep.
  count=self.hits[0]
  if not count:return
  for code in self.hits[1:1+count]:
   k,j=divmod(int(code),4)
   p,v,lot,_=self.air[k]
   if j:self.inlet(j-1,p,lot,-v[2])
   else:self.waste+=lot
   self.source.pop(id(lot))
  for code in self.hits[count:0:-1]:del self.air[int(code)//4]
 def draw(self,u,dt):
  w=Well(self)
  if not w.aligned or w.lip>.080:return
  # Only liquid reaching above the rim after displacement can enter.
  above=w.stock-w.free(w.lip)
  if above<=0:return
  head=above/(pi*w.outer[1]**2*1.e6)
  take=min(above,u.cap-grams(u.a),dt*1350*sqrt(min(1,head/.003)))
  if take>0:
   self.dips.append(dict(tick=self.tick,step=self.serial,take_ml=take,**w.sample()))
   fill=self.well*(take/self.well[V]); self.well-=fill;u.a+=fill;self.flow+=take/.05
 def scoop(self,u,dt):
  # Leading lip sweeps the bed. Pickup cannot exceed local inventory or headroom.
  lip=u.lip();xy=lip[:2]-self.support[0,:2]
  a=u.q[3];z=lip[2]-self.floor(0)
  if z>.055 or abs(xy[1])>.092 or abs(xy[0])>.125 or a<.24:return
  v=u.v[0]+u.v[3]*(u.h*cos(a)-u.r*sin(a))
  if v<=0:return
  delta=XY*widths[0]-xy
  w=np.maximum(0,1-(delta[:,0]/.032)**2-(delta[:,1]/.06)**2)*inside
  avail=self.g[0,:,:11].sum(1)
  thick=np.maximum(0,avail/(widths[0]**2*1e6)-max(0,z-.002))
  weight=w*thick; tot=weight.sum()
  if tot<=0:return
  depth=tot/max(1.,w.sum())
  swept=dt*v*.107*depth*1e6
  f=min(swept*1.38,1.12*u.cap-grams(u.a))
  if f<=0:return
  out=self.g[0]*np.minimum(.48,f*weight/tot/np.maximum(1e-10,avail))[:,None]
  self.g[0]-=out;u.a+=out.sum(0)
  self.rub+=v*depth*50/12;self.press+=depth*26/12
 def grate(self,u,h):
  # Spring feed on a reciprocating rasp. Tooth work removes measured shavings.
  if u.a[P]<=0 or np.linalg.norm(u.q[:2]-self.support[0,:2])>.07 or u.q[2]<.123 or u.q[2]>.20:return
  load=clamp(1850*(u.a[P]/1100/.00086*.001+.002),0,6)
  f=clamp(230*(.030*sin(self.t*23)-u.travel)-1.6*u.rasp_v,-6,6)
  u.rasp_v+=h*(f-.23*load*np.tanh(u.rasp_v*20))/.046;u.travel+=h*u.rasp_v
  work=.23*load*abs(u.rasp_v)*h;u.wear+=work;self.scrape+=work/.05
  a=u.a*min(1.,work/.069/u.a[P]);u.a-=a;self.drop(u,a,h)
 def mechanical(self):
  h=.05/12;wood=self.tools['wood']
  self.cohesion_ns=0.
  self.imp[:]=0;self.impact=self.rub=self.press=self.scrape=self.flow=self.shear=0.
  self.drag[:]=0
  for u in self.tools.values():u.flow=0
  # The first passive substep after unclamping must unload the spring
  # and solve the unilateral seat before a parked tool can sleep.
  active=[u for u in self.tools.values() if u.goal is not None or u.force[2]!=0.
          or u.q[2]>u.home[2]+1e-6 or abs(u.v[2])>.0001]
  if len(active)==1 and active[0] is wood and wood.goal is not None and not self.air and not wood.a.any():
   # The empty spoon cannot emit a parcel. No other carrier or inflight
   # material can change this bed until the same 12 substeps have joined.
   state=np.array([wood.w,self.depth,0.,0.,0.,0.],dtype=np.float64)
   m=wood.load;inertia=m*(.002+.23*wood.r**2+.29*wood.h**2)
   buffers=wood.q,wood.v,wood.goal,wood.force,wood.peak,self.support,self.d,self.drag,state
   assert all(x.flags.c_contiguous and x.dtype==np.float64 for x in buffers)
   self.stir_step(*(x.ctypes.data for x in buffers),m,inertia,wood.r,wood.b,wood.h,widths[0],self.floor(0),h)
   wood.w,self.depth,wood.stand,self.shear,self.rub,self.press=state
   self.serial+=12;self.t+=.05;self.tick+=1
   return
  for _ in range(12):
   self.serial+=1
   self.transport(h)
   for u in active:
    x,y,z,a=u.q;d=hypot(x-self.support[0,0],y-self.support[0,1])
    drag=np.zeros(3);base=0.
    if d<.126:base=self.floor(0)
    if u.key=='wood' and d<.104:
     k=220+round(x/widths[0])+round(y/widths[0])*21
     depth=self.d[0,k,0];self.depth=depth
     wet=clamp((depth+.002-(z-base))/.005)
     normal=clamp(500*(base+.003-z),0,1.8)
     drag[:2]=u.v[:2]*(.24*normal+wet*(1.8+depth*47))
     drag[2]=-normal
     self.shear+=wet/12;self.rub+=drag[:2]@u.v[:2]/12;self.press+=normal/12;self.drag+=drag/12
    if u.key=='ladle' and hypot(x-sites[3,0],y-sites[3,1])<.05:base=self.floor(3)
    if u.key=='scoop' and d<.12 and z<.12:drag[0]=max(0,u.v[0])*3.
    u.drive(h,drag,base)
    if u.key=='ladle':self.draw(u,h)
    if u.key=='scoop':self.scoop(u,h)
    if u.i==P:self.grate(u,h);continue
    if a<.01 or grams(u.a)<1e-8 or (u.key=='scoop' and d<.13 and z<.15):continue
    extra=grams(u.a)-u.retained()*u.rho
    if extra>0:
     head=extra*1e-6/(pi*u.r*u.r*u.rho)
     flux=.70*(2*u.r)*sqrt(19.62)*head**1.5*1e6*u.rho
     if a>1.62:flux=max(flux,grams(u.a)*11+3)
     amount=min(extra,h*flux);portion=u.a*(amount/grams(u.a));u.a-=portion;self.drop(u,portion,h)
  self.t+=.05;self.tick+=1
 def heat(self,n=1):
  u=self.tools['wood'];x,y=u.q[:2]-self.support[0,:2]
  self.angle+=.05*22*(x*u.v[1]-y*u.v[0])*self.shear
  u.tip=getattr(u,'tip',22)+.05*((self.plate[0,4]-getattr(u,'tip',22))*.26*self.shear-(getattr(u,'tip',22)-22)*.018)
  for k in range(n):
   for j in range(3):
    if j and self.g[j,:,:11].sum()==0:continue
    self.evolve(self.g[j].ctypes.data,self.d[j].ctypes.data,self.plate[j].ctypes.data,self.vap.ctypes.data,int(j==0),widths[j],x,y,u.v[0],u.v[1],self.shear if j==0 else 0.,self.power,self.target,.05,self.tracers[j].ctypes.data)
   # Thermostatic stock warmers and cold mascarpone cup.
   for a in (self.well,self.tools['jug'].a):
    if a[V]>0:a[Q]+=(81-temp(a))*.05*.06*a[V]*cp[V]
   self.therm+=.05
  self.released=self.released+1 if not any(q.goal is not None for q in self.tools.values()) and not self.air else 0
 def step(self,n=1):
  self.mechanical();self.heat(n)
  loads=self.loads()
  self.peak_load=np.maximum(loads,self.peak_load);self.mins=np.minimum(loads,self.mins)
  self.forcepeak=max(self.forcepeak,self.press)
  if self.picks:
   self.peak_bowl=np.maximum(self.peak_bowl,self.d[1:,:,0].max(1))
  return loads
